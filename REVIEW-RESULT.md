# REVIEW-RESULT: chat-restore-direct-145 (a saved chat comes back without existing twice in RAM)

FIX-FIRST

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (9 files, +749/-29: five commits) read against
`PLAN-chat-restore-direct-145.md` and `REPORT-chat-restore-direct-145.md`, and every gate re-run here CPU-only -
the CUDA build of the changed targets and the HIP syntax check of the changed files included, run myself, not
taken on the report's word. The off path is unchanged and the mechanism works for the shapes the plan names
(pinned in-place host parts, card parts, the D-060 read-again) - but the windowed host tier the same change
implements is broken, and when it is reached with the switch on a valid save is refused and then DELETED. That
is a correctness bug the coder can fix in this branch, so the verdict is FIX-FIRST; it is not a blocked item
(no manager action, no missing tool), so there is no BLOCKED.md.

## Finding 1 (FIX-FIRST, correctness, data loss) - the windowed host tier is taken but never split: a direct read of a windowed chat fails, and the next ask deletes its save

`Store::take_places` (`runtime/conv/src/store.cpp:1438-1457`) reserves the windowed parts' host tiers -
`host_reserve(r, i, ns, err, true)` at `store.cpp:1449`, under the exact condition and the exact `ns` formula
of the code it replaces - but never sets `r.views[i].split = ns`. The code it replaces, `fill_views`, sets it
one line after the same `host_reserve` call (`store.cpp:1323-1324`), and every other `host_reserve` caller
does (`store.cpp:684`->`697` in `slide`, `store.cpp:871`->`891` in `move_record_window`). `take_places` is
the only caller that does not.

The read that follows routes by the split: `fill_piece` sends a windowed part's cells below `v.split` to the
host region and the rest to VRAM (`store.cpp:1419-1421`, `at = hs ? c : (win ? c - v.split : c)`). With the
split left at 0, every cell of a chat longer than its window is routed to the VRAM region; the cells past
`vram.cells` fail the bounds check (`store.cpp:1423-1424`, `n <= 0 || at + n > dst.cells` -> false), the whole
read fails, `service` gives the places back and sets `fetch_err` (`store.cpp:2297-2302`), and the NEXT
`make_resident`/`open` drops the record - file and all (D-013; `store.cpp:1859-1863` -> `drop` -> `forget`,
which removes `r.file`, `store.cpp:2786-2799`). A valid save is destroyed by the feature meant to save it.

Reachable in production, not only in the abstract: the parts are windowed for every family whose K/V is
`Tier::both` - glm (`models/glm/glm_spec.hpp:217`), ik2 (`models/ik2/ik2_state.cpp:23-28`, ik2-kvstream-144),
the toy family (`app/model_host/tests/toy_family.cpp:527`) - and `sc.window_cells` is the host's generic
`--kv-window` (`app/model_host/host_main.cpp:1200`), set AUTOMATICALLY to a nonzero window under card pressure
by `resolve_window` (`app/model_host/host_main.cpp:640-672`: "all of it does not fit the cards; the widest that
does"). A long saved chat of a windowed family, restored with `SAGUARO_RESTORE_DIRECT=1`, is exactly this.
(QFN's own spec has no `Tier::both` part - its K/V is pinned-host or VRAM, `models/qfn/qfn_spec.hpp:237-239` -
so the measured P40 shape is not windowed; the pinned shape IS covered by the new tests' in-place case. But
step 6 makes the switch shared by every engine, and the windowed branch is code this branch adds.)

Proven empirically, not only by reading - `scratch/repro_windowed_direct.cpp` (toy spec, one 200-token chat,
saved with `window_cells` 0, reopened with `window_cells` 64, the window a config across a restart may change),
linked against the branch's own freshly built `libsaguaro_host.a`/`libsaguaro_toy_family.a`;
`scratch/repro_windowed_direct.log`:

```
direct=0 window_cells=64: make_resident OK (), tier=0, views=4
direct=1 window_cells=64: make_resident FAILED (conv: ... is damaged or does not match the model's state parts), tier=2, views=0
direct=1 second ask: make_resident FAILED (...), records left 0, its file still there: 0
```

The same save comes back with the switch off and is refused - and then deleted - with it on. The error text
("is damaged or does not match", `store.cpp:2465`/`store.cpp:2671`) blames a file that is intact; see nit 3.

No test combines `window_cells > 0` with `restore_direct`, which is why the suite is green around this:
`models/qfn/tests/qfn_store_test.cpp` never sets `window_cells` (and the qfn spec has no `Tier::both` part to
window), and `app/model_host/tests/host_loop_test.cpp:3132`'s windowed case runs the switch off. The fix is
one line in `take_places` (`r.views[i].split = ns;` after the `host_reserve` succeeds) plus a windowed test -
the repro above is the shape.

## Finding 2 - the `older`-saves check is not exercised against the mechanism, and the report says it is

Plan step 4 requires the `older` saves check kept. The mechanism's older fallback - `read_log`'s second
`read_commit` attempt, which fills the places straight from the older commit (`store.cpp:2535-2536`) - is
exercised by no test with the switch on. The new section (`models/qfn/tests/qfn_store_test.cpp:394-674`)
covers identity (header/index only), a checksummed byte flipped, rollback below the end, a cancel mid-read and
two chats at once; there is no older-save case. The existing `older` coverage (`runtime/conv/tests/store_test.cpp:588`,
`host_loop_test`'s window-points case) runs the switch OFF. Yet
`REPORT-chat-restore-direct-145.md:39-41` says the step 4 checks "are the step 1 test and hold unchanged - they
are in `db827d056d` and pass against the mechanism", and `:47-48` lists `older` among the checks that hold.
For `older` that claim is not true: the code path looks right (the older commit's smaller image fills places
sized for the newer fed; `service`/`make_resident` handle `older` as the off path does), but it is unverified
against the mechanism - and Finding 1 shows what unverified branches of this mechanism do. A test that writes
a second, older save and refuses the newer one (or flips a byte in the LAST commit of a two-commit file) would
close it.

## Nits (none blocking on their own)

- **N3 - the failure text blames the file.** A direct read that fails by routing (`store.cpp:2465`,
  `store.cpp:2671`) says the file "is damaged or does not match the model's state parts"; with Finding 1 the
  file is perfectly intact. Distinguishing "the places refused it" from "the file is bad" would have saved the
  first hour of this review and will save the next debugger.
- **N4 - "one commit per step" (PLAN:3-4) was not kept for steps 2-4:** they landed as one commit
  (`2076758064`). The report discloses it with a technical reason (`REPORT:36-41`: a half-direct store whose
  `views` and `parked` disagree is a state no test covers) - the reason is sound and the content of all three
  steps is there, so this is a disclosed process deviation, not a missing item.
- **N5 - the new "identity" case does not touch the mechanism.** `models/qfn/tests/qfn_store_test.cpp:661-673`
  checks only that `load_dir` does not index a file of another layout - the header check it verifies is
  unchanged code. Fair as "the check stands where it stood", but it adds nothing against the direct path.

## What I re-ran here (no card of any kind; every log under `scratch/`)

- **CUDA build of the changed targets** (`scratch/build-cuda`, cache verified against the brief's flags:
  nvcc `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`, `MAYA_GGML_DIR`
  `/data/llm/toolchains/llama.cpp-3cf03257`, `MAYA_BUILD_TESTS=OFF`). I deleted the three changed sources'
  objects first (`store.cpp.o`, `host_loop.cpp.o`, `host_main.cpp.o` under
  `CMakeFiles/saguaro_host.dir/`), so this is a fresh compile, not a relink: `nice -n 10 ninja -j 6
  saguaro-model` - **rc 0** (`scratch/review_cuda_build.log`), all three recompiled, `libsaguaro_host.a` and
  `saguaro-model` linked. The one warning is `store.cpp:1533`'s unused parameter in `points_fit` - verified
  pre-existing at the base (`git show a13b49abf2:runtime/conv/src/store.cpp` carries it at `:1441`; the diff
  mentions `points_fit` zero times), as the report says.
- **HIP syntax check of the changed files** (`scratch/review_hip_configure.log`, build dir `scratch/hip-review`).
  I ran `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` myself and stopped it the moment its one-time
  configure wrote the 758-entry `compile_commands.json` - the 668-file sweep was NOT run; the integration runs
  it once. Then, each entry's own recorded command with `-fsyntax-only` in place of its `-c`/`-o`: the three
  changed sources - `runtime/conv/src/store.cpp` (two database entries, both **rc 0**),
  `runtime/sched/src/host_loop.cpp` **rc 0**, `app/model_host/host_main.cpp` **rc 0**. The two changed headers
  have no entry of their own and are reached through those TUs: `store.hpp` is included by all three
  (`runtime/sched/include/saguaro/sched/host_loop.hpp:22`, `app/model_host/host_main.cpp:8`, and
  `runtime/conv/src/store.cpp:2`), and `store.hpp:49` includes `session_io.hpp`. The changed test programs are
  absent from the database (`MAYA_BUILD_TESTS=OFF`) - they have no HIP part; `docs/SETTINGS.md` is a doc. The
  only warning in the log is the pre-existing `points_fit` one above.
- **The ctest set, one module at a time, CPU only** (fresh compiles of the changed sources for all four,
  `scratch/review_test_build.log`): `qfn_store_test` **OK** rc 0 - the new section's printed figures match the
  report exactly (`one copy 72831040 B, the chat holds 78172288 B, the bound 97715360 B`);
  `host_loop_test` **OK** rc 0 (its D-060 case passes, the line read from the pipe inside the test);
  `store_test` **ok**; `store_stress_test` **ok** (5 seeds, 2 forks of a parked history). Logs:
  `scratch/review_qfn_store_test.log`, `scratch/review_host_loop_test.log`, `scratch/review_store_test.log`,
  `scratch/review_store_stress_test.log`. These re-prove the off path's regressions against the rewritten
  `read_commit` bits loop.
- **The RULES env-switch procedure's checks:** `tools/check_env_ban.py` **rc 1** on its one pre-existing site
  (`tools/gate/small_ram.py:677`, present at the base, the file unchanged base..HEAD); the new
  `SAGUARO_RESTORE_DIRECT` read is in `app/`, outside the C++ scan's `src/`/`engines/` scope
  (`tools/check_env_ban.py:22`), as `SAGUARO_HOST_RECENT_S`'s is - `config/env_reads_allow.txt` carries no
  `app/` line (0 of 2357). `tools/gen_env_switch_table.py --check` **rc 0** (`serve/env_switches.py`
  unchanged). `tools/gen_settings_doc.py --check` **rc 0**; the new row (`docs/SETTINGS.md:344`) is the
  hand-written table's, beside the other host switches.
- **No GPU of any kind:** no GPU test binary (all four modules are host-memory), no engine start, no
  `nvidia-smi`/`rocm-smi` load. The only binaries run are the branch's own CPU test programs and my scratch
  repro.

## Correctness, threads and locks, read term for term

- **The off paths are unchanged.** Every new statement sits behind `cfg_.restore_direct` (default false,
  `store.hpp:117-121`) or a non-null `direct` parameter (default `nullptr` at every old call site:
  `store.hpp:496,498,527`, `store.cpp:2387-2388`). `fetch`'s new `queued` return happens only in the direct
  branch, so `host_loop.cpp:766`'s and `:1022-1023`'s new arms cannot fire with the switch off; `hold`'s
  D-060 arm is guarded by `store_.config().restore_direct` (`host_loop.cpp:956`). The shared `read_commit`
  rewrite (the `Fresh`/`Job` structs, `store.cpp:2592-2656`) is behaviour-identical for the staged path - the
  bits loop walks the same arrays in the same order (`fr.first`/`base` reproduce the old running `x`; the
  `fixed` lambda's `next - 1` is the array `want` just consumed) - and `store_test`/`store_stress_test` re-run
  green over the append/checksum/crash mix. `host_reserve`'s `taken` defaults false; with it false the body is
  the old code (the `std::max` type fix is a no-op: `h.cells` is already `int64_t`).
- **The direct read's concurrency is sound.** The read runs on the store's reader threads through
  `begin_direct_read`'s lambda (`store.cpp:1462-1474`), writing only into the places `take_places` took - the
  record's tier stays `file` meanwhile, `dir_room`/`give_saved_copies`/`rest_in_file` all skip records with
  `r->fetch`, `settle` touches only device records, and the record is deleted by no path while its fetch runs
  (every `forget`/`drop` caller skips a fetching record or runs after `service` collected it), so the lambda's
  captured `rec = &r` cannot dangle. `fill_piece` is const and its concurrent calls from `on_threads`
  (`store.cpp:2659-2669`) write disjoint ranges through `mem_.copy` - the same concurrent-copy pattern
  `each_fixed` already uses (`store.cpp:1477-1495`). The `thread_local` staging buffer is per thread. No new
  lock exists, so no nested acquire. New stderr lines are single `fprintf`s, as the file's are.
- **The failure paths give the place back and stay consistent.** A failed or mismatched direct read frees the
  views and returns the record to `Tier::file` with `fetch_err` (`store.cpp:2277-2281`, `2297-2302`); the next
  ask drops it (D-013), as the off path does. The `older` fallback keeps the off path's meaning (fed replaced,
  `older` set, `make_resident` refuses with "only an older save of it reads" - `store.cpp:1878-1881`, after
  `service` already loaded the older commit into the places, which are sized for the larger fed and so hold
  it). The checksummed-byte case re-proves a flipped byte fails the read and the file goes (test green).
- **The D-060 read-again is the rule's shape.** `hold`'s arm (`host_loop.cpp:953-967`) fires only for a row
  still `Phase::opening` on a file-tier match after the stuck clock, clears `busy`/`match`/`rec` and re-asks
  immediately (`hold.next = 0`); the row then goes through `open` as a new chat, the old record stays on its
  file (`files >= 1` checked in the test), and the one log line says it. The test proves the control (switch
  off: `memory_ends` 1, error) and the on path (same tokens as `toy_greedy`, `reused == 0`, the file kept).
- **No paths outside the repo, no secrets.** No added line carries an absolute path or a secret; the tests
  write under `fs::temp_directory_path()` as the suite has always done.
- **D-069 clean.** "P40" appears only as the measurement's history (report, test comment `qfn_store_test.cpp:396`);
  no decision anywhere keys on a card's product name - the switch reads no facts, and the memory figures come
  from `host_free`/`keep_bytes` as before.

## Plan conformance

Every numbered item `PLAN-chat-restore-direct-145.md` requires, each marked done (commit) or missing:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | A test that shows it: one copy fits, two do not; save, reopen, `make_resident` | done - `db827d056d`; the off path fails there and the on path comes back (figures reproduced above). The shape is non-windowed; the windowed shape - where the mechanism is broken (Finding 1) - is not in it |
| 2 | Pinned in-place host parts read straight into their place, piece by piece (<= 64 MiB staging), on the reader threads; loop thread takes the places (memory first); shortage leaves the record on its file; a failed read gives the place back | done for the shapes the plan names - `2076758064` (`take_places`, `begin_direct_read`, `fill_piece`, `kStage`, the reader-thread lambda); the windowed host tier the same commit implements is broken - **Finding 1, FIX-FIRST** |
| 3 | Card parts staged piece by piece too, never a whole part when the room is short | done - `2076758064` (`read_file`'s staging loop `store.cpp:2455-2471`, `read_commit`'s chunk jobs `store.cpp:2617-2621,2658-2669`) |
| 4 | Checks kept: the file's identity, checksums, `older` saves, `rollback` below the end, a cancelled request while the read runs, two chats coming back at once | done with a gap - identity/checksum/rollback/cancel/two-chats tested and green in `db827d056d`; `older` is kept in code but exercised by no test against the mechanism, and the report claims it is - **Finding 2** |
| 5 | Still no room and no other answer running: the save is a cache (D-060), the chat read again from its prompt, said in one log line | done - `31b49a0e0e` (`host_loop.cpp:953-967`) + its test (`host_loop_test.cpp:1972-2038`, green) |
| 6 | All engines on the host share this: no family name in the code | done - `777b4497f6` (`host_main.cpp:1249-1257`, the generic switch; no family name in any added line - verified by reading the diff) |
| 7 | Report: before/after peak RAM from the test, the ctest set, what is left for a card test | done - the figures reproduce exactly (`REPORT:58-63`), the four ctest modules re-ran green here, the card runs are listed (`REPORT:89-96`) |
| 8 | "One commit per step" (PLAN:3-4) | deviation - steps 2-4 merged into `2076758064`, disclosed with its reason (`REPORT:36-41`); nit N4, the content of all three steps is done |

Nothing is deferred by the coder. The verdict is FIX-FIRST on Finding 1 (a correctness bug - data loss on a
reachable production shape - in the change's own mechanism), reinforced by Finding 2 (a required check the
report counts as done but no test exercises against the mechanism).

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - `ls` fails). Checked instead:
`ref/RULES.md`'s 12-28 env-switch procedure (the read sits in `app/`, outside `check_env_ban`'s C++ scan of
`src/`/`engines/`, as `SAGUARO_HOST_RECENT_S`'s does; `config/env_reads_allow.txt` carries no `app/` read;
`gen_env_switch_table.py --check` rc 0 with `serve/env_switches.py` unchanged; the hand-written
`docs/SETTINGS.md:344` row exists and `gen_settings_doc.py --check` rc 0); the brief's D-069 (no decision by a
card's product name) - clean above; D-060 (the save is a cache) - implemented by step 5 and matching the rule's
words. `tools/review_lint.py` run on this file: OK.

## The card runs the manager still owes (none run here)

Restated from `REPORT:89-96`, unrun in this review - no GPU test binary, no engine start, no `nvidia-smi` or
`rocm-smi` load:

1. **P40**: the same 329,611-token chat after a restart with `SAGUARO_RESTORE_DIRECT=1` - it comes back where
   it ended with ERR-2 today, and the restore's peak RAM is the places, not places + the whole file. Note: the
   QFN spec has no `Tier::both` part, so this run does NOT cover the windowed path - after Finding 1's fix, a
   windowed family's run (glm/ik2 under `--kv-window`, or the coder's new windowed test on a card box) is what
   covers it.
2. **mortar**: a 1M chat, time to first word not worse than the parked path.
3. **The full HIP sweep** (the 668-file `tools/hip_syntax_check.py` run) and the full CUDA builds - which
   integration runs once. I ran the configure and stopped it before the sweep, as instructed.
4. The switch stays off until those measure it (`host_main.cpp:1253` turns it on only for `1`); after Finding 1
   lands and its windowed test passes, the off-until-measured rule still stands.

## Disclosures

- I wrote `REVIEW-RESULT.md` only (it replaces the previous integration's review file that sat at the tip; the
  brief names this file as the only writable one) and committed it named-path `-f` past the shared git-dir
  exclude, the standing pattern. No code, no test, no plan/report file was edited; nothing else committed.
- `scratch/` holds every log and the repro: `review_cuda_build.log`, `review_hip_configure.log`,
  `hip-review/` (the configure's folder), `review_test_build.log`, `review_qfn_store_test.log`,
  `review_host_loop_test.log`, `review_store_test.log`, `review_store_stress_test.log`,
  `review_settings_doc.log`, `review_switch_table.log`, `review_check_env_ban.log`,
  `repro_windowed_direct.cpp`, `repro_windowed_direct.log`, `hip_review.pid`.
- Relative paths only; the only absolute paths are the toolchain paths the brief names, as the HIP configure's
  own arguments. One `cd scratch/build-cuda` slipped into a subshell (inside the worktree, the command after
  it failed and no later step used it); everything else ran from the worktree root with `-C` forms. No `git
  stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no questions asked. The HIP configure was stopped by PID
  (the one the background launch printed) the moment its database appeared.
- Test modules run one at a time, as instructed. The four are the report's ctest set - the plan names the two
  test files and "the ctest set"; `store_test`/`store_stress_test` are the set's regressions over the rewritten
  shared `read_commit` path, so I ran them rather than take them on trust.
- The repro was compiled against the branch's own sources as built here (`scratch/build`'s fresh objects,
  `MAYA_BUILD_TESTS=ON`, Release), and its two runs (switch off / on) use the same save, the same spec and the
  same window - the only difference is `sc.restore_direct`.
- No GPU of any kind was used at any point.