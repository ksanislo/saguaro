# P125u review (local agent, no GPU) - git diff d210adc7..HEAD vs PLAN-p125u-ik2-elastic-3.md / FIX-REPORT.md

MERGE-WITH-NITS

(The coder's report named in the task - REPORT-p125u-ik2-elastic-3.md - does not exist; FIX-REPORT.md,
commit 057385eee, is this round's report and was reviewed as such. The round under review is fe9580df5..HEAD:
76898cdc6 (a4 helpers + test), 887196abe (a4 in the engine), 5b3a95a5f (give-back lines), a42977260
(one allocation per commit), a0f4ab25d (load mem lines), 610d11aa2 (try-skip + per-try lines), 057385eee
(the report). Earlier commits in the range carry their own reviewed rounds, 37c7523ca / 85c5df977 / fe9580df5.)

## MEDIUM

1. The drafter try-skip decides on an estimate the measurement itself was introduced to distrust, and it
   changes the feature-OFF path (ik2_main.cu:9400-9411, draft_room at :5591-5601). A try is skipped when
   `keep + est > fr_pre + 64 MiB`, `est` being `draft_room` - which charges the drafter's whole file bytes,
   while the load keeps folded/Q8 tables and frees its temporaries (ik2_draft.cu:833,853,897 - the kept
   scopes - and ik2::draft::bytes is what the old drop measured, :9440-9450). The skip misfires exactly when
   est exceeds the measured footprint by more than 64 MiB plus the fit's slack: on such a card the drafter the
   measurement would have accepted is silently left out - drafting lost, no GPU run, no error. Two aggravating
   points: the gate is `g_fast_want`, not `g_kv_vmm`, so with SAGUARO_IK2_KV_START=0 (elastic OFF) the load's
   drafter decision is no longer the P125e/P125o measurement-only one, against the byte-identical-OFF rule;
   and in the SAGUARO_IK2_DRAFT_GPU setup (:9346-9389) the drafter's bytes land on GPU N while `est` is
   compared against GPU 0's free - the old code accepted it whenever GPU 0 kept `keep` (the remote path's
   whole point is GPU 0's full tier). Fix: gate the skip on the elastic start (`g_kv_vmm`, where the five-minute
   load actually was) and exclude `g_drem.dev >= 0`; better, compare a lower bound (context rows + a fraction
   of the file) or a tolerance at least `est - ik2::draft::bytes`-sized, keeping the measurement as the decider
   everywhere else. The requested fail-fast (268381873 FIX-FIRST 2) is otherwise delivered and its timing claim
   checks out: the per-granule create loop a42977260 removed was the only load step the two card rows' minutes
   can belong to.

## NIT

2. The five `load mem` lines (ik2_main.cu:1634-1645, called at :8390, :8629, :8819, :9330, :9503) and the two
   per-try lines (:9405, :9412) print on every load, including layouts where the elastic start is never taken.
   stderr only - stdout, the protocol and the Monitor's NOTEs are untouched on the OFF path - and FIX-REPORT.md
   104-106 says so; a card-diffing tool that diffs engine stderr will see a diff with the feature off. Accept
   or fold both behind `g_kv_elastic` if stderr must stay byte-identical.

3. After a `--drafting auto` measurement the trial-end give-back (:10488, `reset()` before it) unmaps down to
   high-water 0 - the start step's chunks included - so the KVVRAM READY line (:10548-10550) can print
   `committed=0`, against its comment "the free rest at the load is the ceiling minus the start step", and the
   first request re-commits the start step instead of the load having pre-committed it. Consistent with a4's
   high-water rule and costless (one host-side commit), but either floor the trial give-back at
   `g_kv_commit`'s chunks or fix the comment's wording.

## INFO

4. Pre-existing, unchanged: the HIP commit error string always claims "out of device memory (hipMemCreate)"
   for any hipMemCreate failure (ik2_vmm.hpp:282); the CUDA branch distinguishes OOM (:169-170).

## Checks that hold (with the evidence)

- Give-back never races a kernel (the 1.2.4-pre trim crash): kv_give_back waits on every device's compute
  stream and the streaming copy stream before any unmap (ik2_main.cu:1890-1891); the only other unmap paths are
  the commit-failure unwind, which unmaps only what that call just mapped, before the request launched anything
  and after the same rule mapped nothing anyone could read (:582-586, ik2_vmm.hpp:188-191/300-303), and
  close() at load failure. Streams that never sync in give_back - g_cs (expert copies, :2483-2554), g_lend.st,
  P.s, T.s, R.s - none read the global K / V ranges: lend_init only runs on the offload branch behind g_off
  (:3898, :9769/:9729), which elastic excludes via fits=true and off_set != 1 (:8197-8213), so no expert ever
  lends from these chunks, as claimed.
- The four give-back call sites sit host-side between the requests, after the last kernel their high-water can
  follow and before the next line is read: trials' end before READY (:10488), unpark-grow failure after
  reset() (:11141 with :11115-11127), cancelled read after the rewind/reset (:11332 with :11311-11326), request
  end after DONE (:11554, hist final at :11337-11339/:11501). kv_live (:10257-10261) is exactly
  {hist.size, snapshot positions} - parked conversations hold their rows in host RAM and re-commit on unpark
  (a3, reviewed), and --parallel / two GPUs / tp never take the elastic start (ik2_plan.hpp:39-43).
- Free-list / mapped-bytes invariant: chunk bytes are granule multiples by construction (ik2_plan.hpp:58-62),
  every buffer commits in lockstep (:8712-8733, :576-603), give_back unmaps to `used * chunk_b` after the
  bookkeeping (:1892-1897), and a re-commit's memset (:594-601) makes a given-back chunk read zeros, as the
  test walk asserts (tests/ik2_plan_test.cpp:111-170, the 262144 row: 8 load, 15 at 60K, 5 back at 40960,
  re-commit, all 64 free at session end).
- One allocation per commit (a42977260) keeps whole-mapping unmaps: one create per span, per-granule maps at
  increasing offsets, release after mapping so the mappings hold the memory, one access grant, and the failure
  unwind unmaps exactly what the call mapped and restores `mapped` (:148-194 CUDA, :264-306 HIP). shrink unmaps
  granule by granule from the top (:196-204 / :307-315); close unmaps all before AddressFree (:205-210 /
  :316-321).
- HIP equivalents exist for every VMM call in both branches, signature-symmetric with CUDA (reserve, create,
  map with offset, setaccess, unmap, release, address-free, granularity, the supported attribute); the no-API
  HIP stub keeps the engine on the a1 fallback (ik2_vmm.hpp:324-344). Not compiled here - no ROCm on this box,
  same caveat as the report's.
- Locks/threads/stdout: kv_give_back takes no lock; the serve loop is the only thread touching the GPU (the
  watchdog only reads atomics and _Exits, :4965-4987; the stdin thread only queues lines under in_m); the
  NOTE kv: line prints to stdout only where serve_maya and fflushes whole (:1909-1914), all four call sites
  pass serve_maya; KVVRAM (:10548) is gated on g_kv_vmm, so an OFF load prints nothing new on stdout.
- Generated file rule: serve/qfn_engine.py, engines/qfn/serve/server.py and
  tools/saguaro/extract_qfn_engine.py appear in no commit of the range (no Python changed).
- No absolute paths outside the repo and no secrets in the diff (grep of added lines: only prose "tokens").
- Ran the plan's module, alone: ik2_plan_test rebuilt from HEAD - `ok` (80 checks: the 45 carried plus the 35
  a4 ones, tests/ik2_plan_test.cpp:111-170). saguaro-ik2 rebuilt in scratch/build-ik2-elastic-3b (sm_75,
  CUDA 13.1) after touching ik2_main.cu: clean but the three pre-existing warnings (g_apu :1617, Shards::num
  :200, kFaRawQ4). No GPU run; no source edited (touch left the tree clean).
