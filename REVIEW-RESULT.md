# REVIEW-RESULT: chat-restore-direct-145 re-review (a saved chat comes back without existing twice in RAM)

MERGE-WITH-NITS

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (11 files, +1281/-279: the five original commits, the
prior review `35c892ae1e`, and the fix round `052fc8df65` + `c3c03babf1` + `25271a5598` + the FIX-REPORT
`02a2930d56`) read against `PLAN-chat-restore-direct-145.md`, `REPORT-chat-restore-direct-145.md` and
`FIX-REPORT.md`, with every gate re-run here myself, CPU-only and no GPU of any kind. The prior review's two
FIX-FIRST findings are fixed and verified below, term for term and by re-run; what remains are the two nits the
fix round left unchanged with their reasons (N4, N5), both disclosed and both classified non-blocking by the
prior review on facts unchanged since. No new finding of any severity. The verdict is MERGE-WITH-NITS; the card
runs the manager still owes are listed below, none run here. There is no blocked item (no manager action, no
missing tool or file, no scope decision), so there is no BLOCKED.md.

## The prior review's findings - status of each

### Finding 1 (was FIX-FIRST, correctness, data loss) - the windowed host tier: FIXED, verified

The review's bug: `take_places` took a windowed part's host tier but never set `views[i].split`, so `fill_piece`
routed every cell past the window to VRAM, the read failed, and the next ask dropped the record - file and all
(D-013). The fix (`052fc8df65`) is two lines, and I verified both against the code they must match:

- `runtime/conv/src/store.cpp:1458`: `r.views[i].split = ns;` right after the `host_reserve` succeeds - the same
  position `fill_views` sets it (`store.cpp:1323-1324`) and `slide` (`:684`->`:697`) and `move_record_window` do.
  The condition and the `ns` formula match `fill_views` term for term: `used + max(1, pad_) > vram.cells`
  (`:1451` vs `:1321`) and `down(state, max(0, used + 1 - vram.cells / 2))` (`:1452` vs `:1322`).
- `store.cpp:1426`: the host tier's copy now ends at the split - `if (hs) n = std::min(n, v.split - c);` where
  before it carried the whole rest of the image (`n = e - c`, uncapped) into the host region. With the cap, a
  windowed part lays out exactly as `fill_views` does (`:1367-1369`): host tier cells [0, split) at offset 0, the
  VRAM region the tail [split, used) at [0, used - split) - `fill_piece`'s `hs` branch copies [c, min(e, split))
  and the next iteration routes [split, e) to the VRAM region at `at = c - v.split` (`:1421`), capped by
  `reg.cells` (`:1427-1428`).

The second half of the bug (the uncapped copy: with the split set but the copy uncapped, the read succeeds with
the card's window left empty and the model refuses the state) is real in the pre-fix code, and the review's
"one line plus a windowed test" would not have caught it - the review's own repro checked `make_resident` alone.
The coder caught it with the new loop test (the FIX-REPORT's account matches the code) and fixed it; the
windowed test verifies the state through the toy model's own cross-tier hash re-derivation
(`app/model_host/tests/toy_family.cpp:273-278`), the check that refused the empty window.

The windowed test (`app/model_host/tests/host_loop_test.cpp`, `windowed_direct_case`, both seats, registered in
`main`): the toy `cells` part is `Tier::both` (`toy_family.cpp:527`) and `window_cells` caps a windowed part's
VRAM region (`store.cpp:471`, `min(cells, cfg_.window_cells)`), so a 900-token chat under a 256-cell window
forces a real slide; save, control with the switch off over the same folder (proves the save reads windowed),
then the switch on: no error, `toy_greedy` tokens, `reused > 0` (the windowed state came back whole), the record
and its file kept. `host_loop_test` ran green here (rc 0, zero failures).

The fix is behind the switch: `take_places` is reached only from `fetch` under `cfg_.restore_direct`
(`store.cpp:1984-1990`) and from `make_resident`'s `restore_direct` branch (`:1860`->`:1870`); `fill_piece` only
from the two direct-read paths (`:2469`, `:2674`). The off path cannot reach either changed line.

### Finding 2 (was FIX-FIRST) - the `older`-saves check against the mechanism: FIXED, verified

The fix (`c3c03babf1`, `models/qfn/tests/qfn_store_test.cpp`, the direct section beside the checksum case): a
chat saved twice (300, then 330 - the record marked dirty after the direct mutation, as the loop marks a fed
turn, and the test asserts the file grew, so the second commit is real), a byte of the newest commit's first new
chunk flipped at `f1 + 8` (inside the chunk data the commit's table names; the chunk hash covers it, the commit
record and the slot stand), and the restart with the switch on. The assertions are not vacuous: the index still
knows 330 (so the slot and record read), the fallback fires (`older` set, `fed` 300 - so the newest's read did
fail its chunk hash and `read_log`'s second attempt ran, `store.cpp:2538-2543`), its smaller image fills the
places sized for the newer (G4 whole, `make_resident` OK), and the file stays (it read; it was not refused and
dropped). The module ran green here: the line "the older save came back - 300 tokens of the 330 the index knew"
printed, rc 0. No `store.cpp` change - the older mechanism itself was already correct, as the prior review said.

### Nit N3 - the failure text blames the file: FIXED, verified

`25271a5598`: `read_commit` (`store.cpp:2665-2688`) sets an `std::atomic<bool> refused` only when a job's
`fill_piece` fails - a chunk that read whole and hashed but whose place refused the image - and the refusal says
"the places of this store refused <path> ..."; a chunk that did not read or did not hash keeps the
file-is-damaged words (the checksum case - a genuinely damaged file - re-proves that in the green run).
`read_file`'s direct branch (`:2469-2473`) makes the same distinction, naming the part. `read_file`'s catch-all
(`:2489`) sets the generic message only when none stands: on the off path `err` is empty at that point (the
`blobs`/`read_spans` failure paths set none - `read_spans` takes no `err`), so the off path's words are unchanged;
on the direct path a refusal's own words survive.

### Nit N4 - "one commit per step" (steps 2-4 merged): NOT changed - stays a nit, disclosed

Unchanged since the prior review, and the prior review's classification stands on the same facts: the content of
all three steps is done (`2076758064`), the merge is disclosed with its technical reason (`REPORT:36-41`: a
half-direct store whose `views` and `parked` disagree is a state no test covers), and the fix round kept one
commit per fix (`052fc8df65`, `c3c03babf1`, `25271a5598`). Rewriting the branch's history now would change
nothing of content. A disclosed process deviation, not a missing item.

### Nit N5 - the identity case does not touch the mechanism: NOT changed - stays a nit, disclosed

Unchanged, with the structural reason the FIX-REPORT gives and the prior review accepted ("fair as 'the check
stands where it stood'"): a file of another layout is not indexed (`load_dir` drops it, D-013 - the case's own
check), so the direct read never sees it; within one store the full read re-checks identity from the same header
bytes the index read. The plan's step 4 item - the identity check kept - is done; this nit is about the case's
depth against the new mechanism, not a missing item.

## What I re-ran here (no card of any kind; every log under `scratch/`)

- **HIP syntax check of the changed files** (`scratch/rereview_hip_check.log`). The one-time configure was run
  in this worktree by the prior review and stopped the moment its database appeared - `scratch/hip-review/`'s
  `configure.log` records "Configuring done"/"Generating done" with the 668-file sweep NOT run, and I verified
  the 758-entry `compile_commands.json`'s own recorded commands carry the required toolchain
  (`/data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++`, `--offload-arch=gfx1201`,
  `MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` - also in the cache). The database is a configure
  product, independent of source content, so I reused it rather than re-configuring and racing the sweep, as the
  fix round did. Each entry's own recorded command with `-fsyntax-only` in place of its `-c`/`-o`: the three
  changed sources, four database entries - `runtime/conv/src/store.cpp` (two entries),
  `runtime/sched/src/host_loop.cpp`, `app/model_host/host_main.cpp` - all **rc 0** for gfx1201. The two changed
  headers have no entry of their own and are reached through those TUs (`store.hpp` included by all three,
  `session_io.hpp` by `store.hpp` - verified at the prior review, unchanged since). The changed test programs are
  absent from the database (`MAYA_BUILD_TESTS=OFF`) - they have no HIP part; `docs/SETTINGS.md` is a doc. The
  only warning is `store.cpp:1538`'s unused parameter in `points_fit` - verified pre-existing at the base
  (`git show a13b49abf2:runtime/conv/src/store.cpp` carries it at `:1441`; the diff mentions `points_fit` zero
  times).
- **CUDA build of the changed targets** (`scratch/rereview_cuda_build.log`). Cache verified against the brief's
  flags (`scratch/build-cuda`: nvcc `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`,
  `MAYA_GGML_DIR` the pin, `MAYA_BUILD_TESTS=OFF`). I deleted the three changed sources' objects first
  (`store.cpp.o`, `host_loop.cpp.o`, `host_main.cpp.o` under `CMakeFiles/saguaro_host.dir/`), so this is a fresh
  compile, not a relink: `nice -n 10 ninja -j 6 saguaro_host saguaro-model` - **rc 0**, all three recompiled,
  `libsaguaro_host.a` and `saguaro-model` linked. The one warning is the same pre-existing `points_fit`. The
  changed sources live in the `saguaro_host` static lib (`CMakeLists.txt:3933`), linked by `saguaro-model`
  (`:3961`) - those are the targets the change touches; tests are off in this build. Build only - no GPU binary
  run.
- **The ctest set, one module at a time, CPU only** (fresh compiles of the changed sources for all four,
  `scratch/rereview_test_build.log`, rc 0): `qfn_store_test` **OK** rc 0 - the report's figures reproduce exactly
  (`one copy 72831040 B, the chat holds 78172288 B, the bound 97715360 B`) and the new older case's line prints
  (above); `host_loop_test` **rc 0** (its `main` returns 1 on any `CHECK` failure - zero failures: the windowed
  case and the D-060 case hold); `store_test` **ok**; `store_stress_test` **ok** (4 seeds, 1 fork - the count
  varies with timing, rc 0 as the report says). Logs: `scratch/rereview_qfn_store_test.log`,
  `scratch/rereview_host_loop_test.log`, `scratch/rereview_store_test.log`,
  `scratch/rereview_store_stress_test.log`. The two regression modules re-prove the off path's append/checksum/
  crash mix over the rewritten `read_commit` bits loop and the final `store.cpp` (the fix round's two lines +
  N3's words).
- **The RULES env-switch procedure's checks** (`ref/RULES.md` 12-28): `tools/check_env_ban.py` **rc 1** on its
  one pre-existing site (`tools/gate/small_ram.py:677`, `SAGUARO_IK2_SLOT_DIR` - the file unchanged base..HEAD
  and the line present at the base, verified); the new `SAGUARO_RESTORE_DIRECT` read is in `app/`, outside the
  C++ scan's `src/`/`engines/` scope (`tools/check_env_ban.py:22`), as `SAGUARO_HOST_RECENT_S`'s is -
  `config/env_reads_allow.txt` carries no `app/` line (0 of 2357, verified). `tools/gen_env_switch_table.py
  --check` **rc 0** (`serve/env_switches.py` unchanged); `tools/gen_settings_doc.py --check` **rc 0**; the
  hand-written `docs/SETTINGS.md` row exists beside the other host switches. The two pytest modules the RULES
  line names (`serve.test_legacy_env_warn`, `tools.test_settings_doc`) are not test modules the plan names, so I
  did not re-run them (the fix round ran them green; the tool side is what I verified).
- **No GPU of any kind:** no GPU test binary (all four modules are host-memory), no engine start, no
  `nvidia-smi`/`rocm-smi` load. The only binaries run are the branch's own CPU test programs and the compile-only
  gates.

## Correctness, threads and locks, read term for term

- **The off paths are unchanged.** Every new statement sits behind `cfg_.restore_direct` (default false,
  `store.hpp:117-121`) or a non-null `direct` parameter (default `nullptr` at every old call site) or the
  `refused` flag (set only inside the direct jobs). The fix round's two lines are in `take_places` and
  `fill_piece`, reached only under the switch (above). `read_file`'s catch-all guard keeps the off path's exact
  words (`err` is empty at that point on every off-path failure - verified above). The shared `read_commit`
  rewrite is behaviour-identical for the staged path - the prior review read it term for term, and
  `store_test`/`store_stress_test` re-ran green here over the append/checksum/crash mix.
- **The direct read's concurrency is sound, unchanged by the fix.** The read runs on the store's reader threads
  (`begin_direct_read`'s lambda, `store.cpp:1467-1480`), writing only into the places `take_places` took; the
  record's tier stays `file` meanwhile and `service` collects it (`:2270-2313`). `fill_piece` is const and its
  concurrent calls write disjoint ranges - the windowed cap only narrows what one call copies (host [c, split),
  then VRAM [split, e)), and the two regions are distinct memory, so the disjointness `fill_views`' layout
  already has holds. The `thread_local` staging buffer is per thread. No new lock exists, so no nested acquire;
  the `refused` atomic is write-only until the join. New stderr lines are single `fprintf`s.
- **The failure paths give the place back and stay consistent.** A failed or mismatched direct read frees the
  views and returns the record to `Tier::file` with `fetch_err` (`store.cpp:2280-2308`); the next ask drops it
  (D-013), as the off path does. The `older` fallback keeps the off path's meaning (fed replaced, `older` set,
  `make_resident` refuses with "only an older save of it reads" - `:1882-1885`), now proven by the new test.
- **The D-060 read-again is the rule's shape and terminates.** `hold`'s arm (`host_loop.cpp:956-966`) fires only
  for a row still `Phase::opening` on a file-tier match after the stuck clock (with no other answer running -
  `runs` returns early at `:932`), clears `busy`/`match`/`rec` and re-asks immediately (`hold.next = 0`); the
  row then goes through `open` with no match as a new chat (`:758-773`), the old record stays on its file, and
  the one log line says it. `open`'s `queued` arm (`:766`) holds the row on a `take_places` shortage;
  `open_with_root`'s (`:1022-1023`) waits on it. Both arms are unreachable with the switch off (`fetch` returns
  `queued` only in the direct branch, `store.cpp:1988`).
- **No paths outside the repo, no secrets.** No added line carries an absolute path or a secret (verified by
  grep over the diff); the tests write under `fs::temp_directory_path()` as the suite has always done.
- **Generated files:** `serve/qfn_engine.py` and `serve/env_switches.py` are not in the diff; the switch's table
  is the hand-written `docs/SETTINGS.md` row, and `gen_settings_doc.py --check` / `gen_env_switch_table.py
  --check` are rc 0.
- **D-069 clean.** "P40" appears only as the measurement's history (report, test comment
  `qfn_store_test.cpp:396`); no decision anywhere keys on a card's product name - the switch reads no facts, and
  the memory figures come from `host_free`/`keep_bytes` as before. No family name in any added production line
  (verified by grep over the diff: the only family-word hits are the test file's own path and that comment).

## Plan conformance

Every numbered item `PLAN-chat-restore-direct-145.md` requires, each marked done (commit) or its status:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | A test that shows it: one copy fits, two do not; save, reopen, `make_resident` | done - `db827d056d`; the off path fails there and the on path comes back (figures reproduced above); the windowed shape now has its own test (`052fc8df65`) |
| 2 | Pinned in-place host parts read straight into their place, piece by piece (<= 64 MiB staging), on the reader threads; loop thread takes the places (memory first); shortage leaves the record on its file; a failed read gives the place back | done - `2076758064`, and the windowed host tier's split is now set and routed correctly - `052fc8df65`, verified above |
| 3 | Card parts staged piece by piece too, never a whole part when the room is short | done - `2076758064` (`read_file`'s staging loop `store.cpp:2460-2477`, `read_commit`'s chunk jobs `:2624-2628,2666-2680`) |
| 4 | Checks kept: the file's identity, checksums, `older` saves, `rollback` below the end, a cancelled request while the read runs, two chats coming back at once | done - identity/checksum/rollback/cancel/two-chats tested and green in `db827d056d`; `older` now exercised against the mechanism with the switch on - `c3c03babf1`, ran green here |
| 5 | Still no room and no other answer running: the save is a cache (D-060), the chat read again from its prompt, said in one log line | done - `31b49a0e0e` (`host_loop.cpp:956-966`) + its test, green here |
| 6 | All engines on the host share this: no family name in the code | done - `777b4497f6` (`host_main.cpp:1249-1257`, the generic switch; no family name in any added production line - verified) |
| 7 | Report: before/after peak RAM from the test, the ctest set, what is left for a card test | done - the figures reproduce exactly (`REPORT:58-63`), the four ctest modules re-ran green here, the card runs are listed (`REPORT:89-96`, `FIX-REPORT:151-163`) |
| 8 | "One commit per step" (PLAN:3-4) | deviation - steps 2-4 merged into `2076758064`, disclosed with its reason (`REPORT:36-41`); nit N4 above, the content of all three steps is done; the fix round kept one commit per fix |

Nothing is left undone by the coder: the two FIX-FIRST findings are fixed and verified, the two remaining nits
are disclosed process/depth points the prior review classified non-blocking on facts unchanged since.

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - the `plans/` directory does not
exist). Checked instead: `ref/RULES.md`'s 12-28 env-switch procedure (the read sits in `app/`, outside
`check_env_ban`'s C++ scan of `src/`/`engines/`, as `SAGUARO_HOST_RECENT_S`'s does; `config/env_reads_allow.txt`
carries no `app/` read; `gen_env_switch_table.py --check` rc 0 with `serve/env_switches.py` unchanged; the
hand-written `docs/SETTINGS.md` row exists and `gen_settings_doc.py --check` rc 0); the brief's D-069 (no
decision by a card's product name) - clean above; D-060 (the save is a cache) - implemented by step 5 and
matching the rule's words. `tools/review_lint.py` run on this file: OK.

## The card runs the manager still owes (none run here)

Restated from `REPORT:89-96` and `FIX-REPORT:151-163`, unrun in this review - no GPU test binary, no engine
start, no `nvidia-smi` or `rocm-smi` load:

1. **P40**: the same 329,611-token chat after a restart with `SAGUARO_RESTORE_DIRECT=1` - it comes back where it
   ended with ERR-2 today, and the restore's peak RAM is the places, not places + the whole file. Note (the
   prior review's, still true): the QFN spec has no `Tier::both` part, so this run does NOT cover the windowed
   path.
2. **A windowed family's windowed restore** - what the prior review's Finding 1 broke and `052fc8df65` repairs:
   a `Tier::both` family (glm/ik2 under `--kv-window`, or `windowed_direct_case`'s shape on a card box) under
   pressure, where `resolve_window` sets a nonzero window automatically: the chat comes back whole and its save
   is not lost.
3. **mortar**: a 1M chat, time to first word not worse than the parked path.
4. **The full HIP sweep** (the 668-file `tools/hip_syntax_check.py` run) and the full CUDA builds - which
   integration runs once. The one-time configure's database is in place (`scratch/hip-review/`), verified above.
5. The switch stays off until those measure it (`host_main.cpp:1253` turns it on only for `1`); the
   off-until-measured rule still stands.

## Disclosures

- I wrote `REVIEW-RESULT.md` only (it replaces the prior round's review file that sat at the tip; the brief names
  this file as the only writable one) and committed it named-path. No code, no test, no plan/report/FIX-REPORT
  file was edited; nothing else committed.
- `scratch/` holds every log of this run: `rereview_hip_check.log`, `rereview_cuda_build.log`,
  `rereview_test_build.log`, `rereview_qfn_store_test.log`, `rereview_host_loop_test.log`,
  `rereview_store_test.log`, `rereview_store_stress_test.log`, `rereview_check_env_ban.log`,
  `rereview_switch_table.log`, `rereview_settings_doc.log`. The HIP database and the two build directories
  (`scratch/hip-review/`, `scratch/build-cuda`, `scratch/build`) are the prior runs' configure products,
  verified and reused - not recreated. `scratch/` is gitignored: all of it stays untracked.
- Relative paths only; the only absolute paths are the toolchain paths the brief names, as the HIP database's own
  recorded commands resolve them (the configure's arguments, verified above, not re-typed by any command here
  except the venv python the brief names). No `cd` out of the worktree, no `git stash`, no `pkill -f`/`pgrep -f`,
  no sub-agents, no questions asked.
- Test modules run one at a time, as instructed: the four are the report's ctest set - the plan names the two
  test files and "the ctest set"; `store_test`/`store_stress_test` are the set's regressions over the rewritten
  shared `read_commit` path, so I ran them rather than take them on trust. The two pytest modules the RULES
  12-28 line names are not the plan's and were not re-run (noted above).
- No GPU of any kind was used at any point.