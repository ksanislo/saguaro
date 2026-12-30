VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT-chat-restore-fix-145 - the direct restore's two faults (SAGUARO_RESTORE_DIRECT=1)

Reviewed `git diff d3715530efa3dca080426342366851885c904ac5..HEAD` (the three fix commits 82249a3ce6 /
bf7af19f6c / fe97c4a964 plus the report cc8c7eb35d; 7 files, +365/-6) against PLAN-chat-restore-fix-145.md,
REPORT-chat-restore-fix-145.md and ref/FINDINGS.md (Finding 1.1, Finding 2.1, Nit 2.2). Every gate below was
re-run here CPU-only with no GPU of any kind; the coder's logs were read as evidence, my re-runs are the record.

## Gates re-run in this review (all rc 0)

- CUDA, the changed targets: both changed TUs' objects deleted first, then
  `nice -n 10 ninja -C scratch/build-cuda -j 6 saguaro-model` (nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc,
  arch 75, MAYA_GGML_DIR the llama.cpp-3cf03257 pin, tests off - the cache the branch configured): rc 0,
  2 objects rebuilt (runtime/conv/src/store.cpp, runtime/sched/src/host_loop.cpp into saguaro_host), the only
  warning the pre-existing `points_fit` unused parameter (store.cpp:1538, present at the base - traced with
  git log -L). Log: scratch/review-cuda-model.log.
- HIP, the changed files: the branch's two changed sources carry 3 entries in the one-time configure's database
  (scratch/hip-syntax/configure/compile_commands.json, 755 entries; store.cpp in saguaro_host and hy4_host_check,
  host_loop.cpp in saguaro_host), each run through its recorded command with -fsyntax-only
  (scratch/review-hip-run.py): all rc 0, the only warning the same pre-existing points_fit.
  Log: scratch/review-hip-run.log. The changed test programs carry no HIP part (absent from the database,
  MAYA_BUILD_TESTS=OFF); the changed headers are reached through those TUs. The 668-file full sweep was not run
  here - the integration runs it once.
- tools/check_env_ban.py: rc 0, "env ban: 3195 reads, all in the allowlist (2349 pairs)" - the figures the
  report states, matched. The code diff adds no getenv (0 new reads), so ref/RULES.md 12-28's new-read
  procedure is not triggered. Log: scratch/review-env-ban.log.
- host_loop_test (the plan's step 1 module), one module at a time: rc 0, zero FAILs. The new Finding 1.1 case
  ran on both seats - the queued hold and the root-fallback lines are in the log
  ("slot 0 waits at 0 tokens: no memory for the shared opening" then "the chat is read again from its prompt",
  scratch/review-host-loop.log:455-456, and once more on the second seat). Log: scratch/review-host-loop.log.
- store_test (the plan's step 2/3 module), one module at a time: rc 0, "store_test: ok", zero FAILs
  (scratch/review-store-test2.log; the first run of this review completed to the same result before an
  interruption lost its rc, so it was re-run for the record).
- The coder's ASan evidence, read: scratch/store-asan-red.log shows the pre-fix heap-use-after-free exactly as
  the finding describes it structurally - the Record freed by Store::forget (store.cpp:2798 at the base) via
  drop via save_root's eviction (store.cpp:1688 at the base, the trace's own line numbers), then read (the
  test's oldest->fetch); scratch/
  store-asan-green2.log is clean ("store_test: ok"); scratch/store-plain-red2.log shows the pre-fix undercount
  ("818 of 4096" at store_test.cpp:1312). Green runs re-verified above.

## Correctness - no bug found; the traces

- Finding 1.1 (host_loop.cpp): open_with_root's queued branch (host_loop.cpp:1055-1062) now sets root_held and
  calls hold(), as open()'s queued answer does (host_loop.cpp:786) - the row enters the hold machinery, is
  counted as waiting and not running, so the runs check (host_loop.cpp:946-952) no longer resets every other
  held row's StuckClock while the root-mounter spins - the finding's core fault. hold()'s stuck path gains the
  root fallback after D-060's (host_loop.cpp:989-998): the root_held victim reads its prompt without the
  opening. The row is Phase::reading when open_with_root runs (read_ready is the only caller, host_loop.cpp:
  1100; the phase is set at :869), so D-060's Phase::opening branch (:976) cannot preempt the fallback.
  root_held cannot go stale across rows - admit resets the row with `r = Row{}` (host_loop.cpp:715). The
  fallback is bounded: it clears the flag and hold.next, and a later stuck firing ends the row through the
  normal memory_ends path. The wait-on-running answer (host_loop.cpp:1053-1054) is unchanged, and service()
  completes the read on the loop thread as before.
- Finding 2.1 (store.cpp): save_root's eviction now carries the exemption the other five drop callers carry -
  `q->fetch || q->busy` skipped as victims (store.cpp:1688), with `|| !v` on the break (store.cpp:1691) so the
  count stands over while every root is exempt (bounded and transient - the next save_root evicts again; the
  report discloses it as open question 2). forget()'s backstop (store.cpp:2805-2808) refuses to free a record
  whose direct read is queued or running - IoState has no other under-way state (queued -> running ->
  done/failed; ~SessionIo joins the readers), and done means the reader finished writing into the places, so
  freeing is safe there. The cleanup the early return skips is unreachable for such a record: send_out never
  marks a fetching record (store.cpp:2752) and begin_save refuses a file-tier record, so r.out and r.save are
  null while a direct read runs. The record stays in recs_ and service() (store.cpp:2275+) takes the read over
  - forget's comment "the record stays until service() takes the read over" is accurate. The direct read's
  lambda still holds the RAW Record* (store.cpp:1474-1476, unchanged) - the two layers above are what make it
  safe, as the finding's fix shape asked.
- Nit 2.2 (store.cpp): fetch_held (store.cpp:1985-1988) counts a direct read's taken places through host_held
  (store.cpp:1265+ - the views' host tiers, which take_places took before the read) and a staged read's file
  bytes, in all three counting spots: host_bytes() (:1978), settle's keep bound (:2874) and settle's bound loop
  (:2899). No double count - each record is counted once per spot, file-tier only through fetch_held. A
  non-windowed direct read now counts 0 while it runs (was: the file's bytes) - accurate, the finding's own
  words: the read fills the places, holding no copy; the device regions are the card's bound, not the RAM one.
- The switch stays off: restore_direct's default is false (store.hpp:121, untouched), the env read is unchanged
  (host_main.cpp:1253, only "1" turns it on). queued is produced only under restore_direct (store.cpp:
  1998-2001), so the host_loop change is dead with the switch off; fetch_held returns fetch->bytes when !direct
  (byte-identical to the base's expression); forget's guard is direct-only (dead when off). The one
  unconditional change is save_root's exemption - the plan's mandated shape; see N3.
- Locks, threads, stdout: no new lock, no nested acquire. root_held is touched only by the loop thread
  (open_with_root, hold). forget's guard reads the atomic fetch->state. The new diagnostics are stderr lines
  from the loop thread, like every existing one - no interleaving change. The test's io_tap sleeps only on the
  io thread.
- Generated file: serve/qfn_engine.py is not in the diff (its generator is gone since 12-05; nothing generated
  was touched).
- No paths outside the repo in the code diff (the two toolchain pins appear only in the report's configure
  lines, the pins the brief names). No secrets.

## Tests - they really exercise the change

- host_loop_test's new case (host_loop_test.cpp:1888-1918): the alloc_budget=4 rig refuses the opening's
  take_places on both seats, so the queued hold and the fallback are reached deterministically; the bounded
  run(20000) plus the two end checks and memory_ends == 2 are exactly the plan's "both chats end, in bounded
  time". The log shows the new lines firing on both seats.
- store_test's direct_root_eviction (store_test.cpp:1149-1254): the green run performs a full direct read into
  the places while the ninth root's eviction runs, and checks the read was taken over, the record stands in its
  places (tier device) and answered clean; the second block's bare drop exercises the forget() backstop alone.
- store_test's direct_fetch_counts (store_test.cpp:1256-1320): the taken host tier must count in host_bytes()
  during the read and settle() must keep the record - red before ("818 of 4096"), green after.
- The test diffs are additive - no existing assertion weakened, no test flipped from answered to refused.

## Nits (none blocking)

- N1 (host_loop.cpp:1068-1084): root_held is not cleared when the wait ends by a way other than the fallback -
  a retry after the hold whose fetch now succeeds (mount_root's success, :1069-1074) or whose opening "could
  not be used" (:1078-1082) leaves the flag true for the row's life. If that row later becomes the stuck
  victim for an unrelated shortage, the fallback (:989) fires once with a misleading "no memory for the shared
  opening" line and one extra retry cycle before the normal memory end. Bounded, no memory effect; clearing
  the flag where the wait actually ends would tighten it.
- N2 (store_test.cpp:1179-1203, session_io.cpp:503): the slow-reader tap sleeps before the first file read, so
  in direct_root_eviction the eviction's drop() deletes the file before the reader opens it - the ASan red is
  the read of the freed Record (the test's oldest->fetch), and the backstop block's reader fails to open rather
  than writing into the places. The finding's literal reader-mid-write interleaving is covered by the fix's
  logic (forget's guard refuses while queued/running whether or not the reader opened) and the green run
  exercises the full read-into-places, but the test's timing does not exercise that exact race. The safety
  property the plan names - a record whose direct read is under way is never freed - is verified by both
  blocks. Noting it so the record is straight about what the red proves.
- N3 (store.cpp:1685-1691, the record): save_root's exemption is switch-independent, so with
  SAGUARO_RESTORE_DIRECT off a root with a staged read running or busy is no longer evicted, and the root
  count can stand over kMaxRoots while every root is exempt. This is the plan's mandated shape ("take the
  exemption the other callers have"), it matches the other five callers, dropping a busy or fetching root was
  wrong on its own terms, and it is bounded, transient and disclosed in the report's open question 2. It is
  not a byte-identical OFF path in the strictest sense of that word; recorded here so the manager sees it,
  not as a block - the plan binds the shape.

## Plan conformance

| # | Plan item | State |
|---|-----------|-------|
| 1 | Finding 1.1: open_with_root's queued branch holds as open()'s does; the stuck clock ends the wait with a read without the opening; host_loop_test case, both chats end in bounded time | done (82249a3ce6; re-run here rc 0, the case fires on both seats) |
| 2 | Finding 2.1: save_root's eviction takes the other callers' exemption; forget() itself safe; slow-reader test, ASan build of the store test | done (bf7af19f6c; the ASan red/green logs verified, store_test re-run rc 0) |
| 3 | Nit 2.2: count a direct read's taken places in host_bytes() and settle's bounds while it runs | done (fe97c4a964; the red 818-of-4096 and green verified) |
| 4 | The switch stays off | done (restore_direct default false, store.hpp:121 untouched; no new env read) |
| 5 | CPU tests + CUDA build of saguaro-model + tools/check_env_ban.py | done (all three re-run here rc 0; host_loop_test and store_test one at a time) |
| 6 | REPORT-chat-restore-fix-145.md | done (cc8c7eb35d; its figures - the ban counts, the HIP entries, the CUDA result - matched my re-runs) |
| 7 | One commit each, a test red before and green after | done (three commits, one per step; the test diffs additive) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 12-28 checked
instead - no new SAGUARO_* read (0 getenv in the code diff, check_env_ban rc 0), so the allowlist, switch
table and SETTINGS.md procedure is not triggered; the test-cleanup rule holds (CHECK records and continues, so
the new cases' remove_all runs on a failed check, and the early returns remove the dir); the brief's D-069
checked - clean (no card-product-name decision anywhere in the diff; the card names in the report are the
pre-existing owed-runs lists of other branches). tools/review_lint.py: OK.

## GPU tests left to the manager

None new is owed from a card for these three fixes - all three are CPU-harness shapes proven above (the report
agrees). The branches' owed card runs stand as the report lists them (slow-read-chat's small-ram (c);
chat-restore-direct's P40 330K chat, a windowed family's windowed restore, mortar 1M first word; pause-logprobs'
Qwen4 measurement; ds4's give-way arena run; the full 668-file HIP sweep and the CUDA builds) - none run here.
No GPU test binary, engine or smi tool was run in this review.

## Housekeeping

REVIEW-RESULT.md the only file written and committed (named-path -f past the shared git-dir exclude, the
standing pattern per ref/RULES.md 12-28 and the tree's history); no code edited. scratch/ for every log and
script (review-cuda-model.log, review-hip-run.py, review-hip-run.log, review-env-ban.log, review-host-loop.log,
review-build-tests.log, review-store-test.log, review-store-test2.log). Relative paths only; no cd out, no
git stash, no pkill -f/pgrep -f; no sub-agents; the plan's test modules run one at a time; no GPU load;
no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing pushed (the manager's job).