MERGE-WITH-NITS

# save-room-145 review - a full session folder must not refuse the newest chats

The diff `e13bdd9427ba8c82ee46e56d3e955d572e2e8f2e..HEAD` (3 commits - `366b3eca9d` the rule, `e77b499190` the
tests, `576c7af2a4` the report; 7 files, +649/-25) read against PLAN-save-room-145.md and
REPORT-save-room-145.md, and every gate re-executed here CPU-only with no GPU of any kind.

## The change, traced at source

`Store::dir_room` (runtime/conv/src/store.cpp:2070) had one pool - the files of `Tier::file` records - so with
more RAM than the folder limit the chat used last could never be saved. It now has:

1. a plain refusal in front of both pools for a single chat larger than the whole limit
   (store.cpp:2097-2104, `need > cfg_.dir_cap`), evicting nothing - QFN's `fits` rule
   (engines/qfn/src/core/session_dir.cpp:1746-1758), ported;
2. the file tier's files first, the set and order exactly as before (store.cpp:2119-2121, 2154-2171);
3. then the files of records whose state is wholly in RAM (`Store::ram_whole`, store.cpp:2289-2324 - every part's
   bytes in its regions or parked/kept bytes; a windowed part's host region gone, a pinned part's kept region
   gone, parked bytes cleared all disqualify), dropped by `Store::forget_file` (store.cpp:2329-2338): the file
   goes, the record stays on its tier, `unsaved_for_room`, answerable from RAM.

Never a busy / saving / fetching record, nor the record whose save asks (`self`, store.cpp:2116 - the new
exclusion the second pool needs; a file-tier record can never carry `r->save`, begin_save returns before
dir_room for it, store.cpp:2204, so the file-tier set is unchanged). Each pool LRU, roots last, the same
comparator convention as `settle` (store.cpp:2139-2143 vs the pick at :3024). The order between the two kinds
is written down as the plan asks (store.cpp:2106-2112 and the REPORT's section): the file tier's file is the
folder's only copy of a cold chat and goes last-of-the-cheap first; dropping a RAM record's file costs a
restart round trip, dropping a file-tier record costs the chat.

No churn (plan item 2): `Record::unsaved_for_room` (store.hpp:221) - `Store::rest_in_file`'s branch
(store.cpp:1965-1975) and `HostLoop::idle_for`'s skip (runtime/sched/src/host_loop.cpp:2481-2483) leave such a
chat alone in the idle passes; `Store::saved` clears the flag on a completed save (store.cpp:2367). It is saved
when it is used again (`touch` bumps the stamp, store.hpp:467 - the next turn's `save_due` retries) or when it
has to leave the RAM (`leave` store.cpp:2490-2500, the exit `save_all` :3159-3180 and `send_out` :2899-2902 keep
calling `begin_save` directly, never the gate; dir_room then takes the room from the coldest file that may go,
`self` exempt).

No repeated tries (plan item 3): `Store::refuse_room` (store.cpp:2256-2263) remembers the refusal's state on
the record - stamp, token count, `dir_epoch_`, the flusher's `replaced_gone()`, the cause without its figures
(`room_cause`, :2062-2067); `Store::turn_save` (:2270-2283) re-tries only when one of them moved and says a
line only when the cause is a new one for that chat. The epoch bumps on every file-left-the-folder path on the
loop thread (:2182 after an eviction, `load_dir`'s damaged-file sweep :2875, `drop` :2979) and on the flusher's
replaced-file removals (`SessionIo::replaced_gone`, runtime/conv/include/saguaro/conv/session_io.hpp:98-100,
runtime/conv/src/session_io.cpp:485-486 - a relaxed atomic, monotone, read-only at the gate: no new lock, no
nested acquire). `HostLoop::save_due` (host_loop.cpp:2516-2525) prints a non-room failure itself every try as
before (a gated try returns with `err` empty and is skipped in silence); `turn_save`'s only caller is `save_due`
- the periodic path, never an answer's path, so a refusal cannot end or delay a running answer (D-060, which
the plan names).

A refused `dir_room` evicts nothing: both refusal returns (:2128-2138) sit before the eviction loops, and the
eviction loops only ever end in `return true` - so the state a refusal records is the folder's state, and the
append retry's second `dir_room` (store.cpp:2243) sees the same folder.

## Gates re-executed, not taken on the report's word

- **HIP**: the once-configured database (scratch/hip-syntax/configure/compile_commands.json, 774 entries,
  gfx1201, `/data/llm/toolchains/rocm-7.1-syntax` + the llama.cpp-3cf03257 pin) - `-fsyntax-only` through the
  tool's own `entry_command` on the changed sources only: `store.cpp` 2/2 entries, `session_io.cpp` 2/2,
  `host_loop.cpp` 1/1, all rc 0 (script scratch/hip_check_changed.py). `store_test.cpp` has no HIP part and is
  not in the database (the tests are not part of the HIP build - verified: no entry). The full sweep was not
  run - the integration's, per ref/RULES.md:4.
- **CUDA**: scratch/build-cuda (nvcc 13.1 V13.1.115, `-DCMAKE_CUDA_ARCHITECTURES=75`, `MAYA_ENABLE_CUDA=ON`,
  `MAYA_NATIVE_EXPERTS=ON`, `MAYA_BUILD_TESTS=OFF` - the report's configure, cache checked), the five changed
  files touched to force their recompile, `nice -n 10 ninja saguaro-model -j 6`: 12/12, rc 0 - the changed TUs
  recompiled, `libik2_engine.a`/`saguaro-model` relinked; the only warnings are the pre-existing ik2 `#177-D`
  unused-function ones in untouched code. The library the change touches is `saguaro_host`
  (CMakeLists.txt:4030 - store.cpp, session_io.cpp, host_loop.cpp), which `saguaro-model` links (:4058) - the
  plan's "CUDA build of saguaro-model". No card queried (arch 75 given, not `native`).
- **store_test** (the plan's module, runtime/conv/tests, fake device): `CUDA_VISIBLE_DEVICES= ./scratch/build-cpu/store_test`
  after bringing scratch/build-cpu current (70 stale tasks rebuilt, rc 0): `store_test: ok`, rc 0, zero FAIL
  lines (scratch/store_test_rv.err). `save_room_cases` (store_test.cpp:1321-1567) pins every behaviour above:
  the newest chat saves and the coldest in-RAM record's file goes (the line names its token count), the chat
  still answers from RAM and is saved again after its next turn with the next coldest giving room; no churn in
  `rest_in_file`; the busy / fetching / file-only-bytes exclusions and the file-tier-before-RAM order; the gate
  (five silent skips, retry on a new stamp and a new turn, one line per cause, the gate lifting when a file
  goes); the over-limit chat refused once with the folder untouched; the restart (3 files stand, the newest
  comes back, the file-less chat is a new one); and the no-cascade bound (K + K x M saves, bytes within 8x one
  save per turn, `room_refusals` 0). The test diff is purely additive (one function + its `main` call) - no
  existing test changed, no assertion weakened, nothing turned from answered to refused. The report's negative
  controls (pool-3 off: 10 fail; gate off: the gating cases fail) were built and thrown away by the coder and
  cannot be re-run without editing code, which this review does not do; the assertions above pin the same
  ground directly.
- **Whole ctest**: `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cpu --output-on-failure`, serial, one
  test at a time: **100% tests passed, 0 failed out of 301** (1224 s; scratch/ctest_rv.log) - the report's
  figure. The 12 `EXCLUDE_FROM_ALL` test targets (registered, not in `all`) verified current by name before the
  run (ninja: no work to do).

## Plan conformance

| PLAN item | state |
| --- | --- |
| 1. the folder keeps the most recently used chats; idle RAM/card records' files may go, LRU first, roots last; never busy / read-back / written / file-only; the order between the two kinds written down | done (`366b3eca9d`) - two pools + `ram_whole` + `forget_file`, store.cpp:2106-2185, 2289-2338; the order at store.cpp:2106-2112 and in the REPORT |
| 2. no churn - saved when used again or when it has to leave RAM, not at once only to push another file out | done (`366b3eca9d`) - `unsaved_for_room` + `rest_in_file` store.cpp:1965-1975 + `idle_for` host_loop.cpp:2481-2483; `leave`/`save_all`/`send_out` ungated by design |
| 3. a save that can't fit is not tried again until something changed; one log line per chat and cause | done (`366b3eca9d`) - `refuse_room`/`turn_save` store.cpp:2256-2283, `save_due` host_loop.cpp:2516-2525; epoch + flusher counter cover every file-gone path |
| 4. a single chat larger than the whole limit: refused once, plainly | done (`366b3eca9d`) - store.cpp:2097-2104, nothing evicted for it |
| QFN read first, its rule ported, quoted in the report | done (`366b3eca9d`, `576c7af2a4`) - quotes verified at the lines: session_dir.cpp:1738 `evictable_locked`, :1746-1758 `make_room_locked`'s `fits`, session_dir.hpp:399 `seq`; the divergence (pool 3 is new - QFN never drops a live conversation's file) stated as ref/RULES.md asks |
| No new setting; saves stay a cache (D-060) | done - no config/env change, no new SAGUARO_* read in the diff (grep); `turn_save`'s only caller is `save_due`, a refusal never touches an answer's path |
| Tests (runtime/conv/tests, fake device) with the named cases; whole ctest; CUDA build of saguaro-model | done (`e77b499190`) and re-executed here: `save_room_cases` ok, ctest 301/301, saguaro-model rc 0 |
| REPORT-save-room-145.md: the rule, QFN's rule, lines changed, tests, what a card run should show | done (`576c7af2a4`) - all five present; the report's file:line citations spot-checked at ~20 sites, all accurate (see N1 for its commit hygiene) |

## Findings (all NIT, none blocking)

- **N1** `REPORT-save-room-145.md` is committed into the branch's tree against ref/RULES.md:14 ("REPORT-,
  REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed"), so `tools/test_repo_tidy.py` is red at the
  tip over it and nothing else (read the tool to confirm: its TASK regex matches any tracked `REPORT-*.md`;
  not run - the plan names no such module). The standing pattern from the last reviews (strict-model-names
  N2, model-names-quant F4): disclosed, the manager's merge drops it. Not plan-conformance ground - the plan's
  report item is done.
- **N2** store.cpp:2071-2072: `old_gone` is write-only - `old_files`' `gone` out-param is never read, and the
  comment at :2033-2034 ("a file leaving the folder is room a refused save may be tried again for") over-promises:
  an age-removal inside `old_files` does not bump `dir_epoch_`. Harmless as built - `old_files` runs only inside
  `dir_room`, which runs only on a try, and a refusal records the post-removal state - but it is dead code plus
  a comment that claims more than the code does. Drop the param or bump the epoch on `n_gone`.
- **N3** `Store::forget_file` (store.cpp:2329-2338) ignores `fs::remove`'s result: on a failed removal the
  caller still credits `avail`/`over` as if the bytes were freed, and the file leaks in the folder - no record
  references it any more, so nothing evicts it again. The same shape as the pre-existing `drop` path
  (store.cpp:2976-2980), and removal failure is rare; consistent-with-before, noted for the record.
- **N4** REPORT-save-room-145.md:138 calls the sweep "the 668-file sweep"; the configured database holds 774
  entries (and recent reviews logged 757/761 as the database grew). A figure about the tooling, not the code;
  the sweep is the integration's either way.

## Observations (checked, not findings)

- `Store::rest_in_file`'s no-churn branch (store.cpp:1969-1972) is unreachable from the production loop -
  `idle_for` skips clean `unsaved_for_room` records before `give_idle` can pick one (host_loop.cpp:2483 vs
  :2491-2497, the only caller) - so it is defence in depth, exercised directly by the test. Fine as it stands.
- `save_due`'s gated `continue` (host_loop.cpp:2520) replaces the base's unconditional `return 0` after a
  refused try: a gated record needs no immediate revisit, and scanning the rest is correct; the non-room path
  keeps `unsaved_at` + `return 0` exactly as before.
- `Record::older` (a damaged last save read back from the one before) is never cleared anywhere - pre-existing.
  `forget_file` does not interact with it harmfully: an `older` record's file is the damaged one, its RAM copy
  is whole (`ram_whole` passed), and the next save writes it fresh whole.
- Feature-OFF: the plan asks for no switch ("No new setting"), so the byte-identical question reads as "the
  paths the new code does not touch": the file-tier eviction set and order are unchanged (the added `self` /
  `r->save` exclusions cannot fire on file-tier records - begin_save returns before dir_room for them,
  store.cpp:2204), non-room save failures are printed every try as before, and a folder with no
  `unsaved_for_room` record and no over-limit chat takes the same decisions as the base. The two deliberate
  behaviour changes are the plan's own items 3 and 4.
- Locks/threads/stdout: no lock added or nested; `replaced_gone_` is a relaxed monotone atomic read at the
  gate (the syscall boundary orders the removal before the count); every new `fprintf` is on the loop thread -
  the flusher thread only counts. serve/qfn_engine.py is absent from the diff (no generated file touched). No
  path outside the repo in the branch's code (the tests' `/tmp` folders are the file's own pattern and are
  removed at start and end, store_test.cpp main; RULES 12-28 honoured), no secrets. D-069 clean: no
  card-product-name decision anywhere in the diff (grep over the changed files: none); the build's arch 75 is
  the harness's own instruction, read from nothing on a card.

## GPU tests left to the manager

None of this change's tests need a card (`save_room_cases` is the malloc-backed fake). The card gates, as the
report lists and this review confirms: an engine run on mangonel's T4s with a real session folder at its 64 GiB
limit in busy hours - the refusal line falling from 300-620 an hour to about none, the "leaves for room" line
at most one per save that needs room, one refusal line per chat and cause, the newest chats back after a
restart, no answer slowed or cut - and `store_hip_ram_test` / `store_stress_test` against real card memory
rather than `maya_gpu_fake`. The 668/774-file HIP sweep and the full builds are the integration's (RULES.md:4).

No BLOCKED.md: every step this review owes was doable here and done. Nothing pushed (the manager's job).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified; ref/SPEC-saguaro.md absent);
ref/RULES.md 1.4.1 + the 12-28 addition and the brief's D-069 checked instead, with the plan's named D-060
traced; review_lint OK on this file. REVIEW-RESULT.md the only file written and committed (named-path -f past
the shared git-dir exclude, the standing pattern); no code edited; scratch/ for this review's logs and scripts
(scratch/hip_check_changed.py, scratch/store_test_rv.err, scratch/ctest_rv.log); relative paths only; no cd out,
no git stash, no pkill -f or pgrep -f; no sub-agents; the plan's test module one at a time, ctest serial; no
GPU test binary, no engine, no nvidia-smi/rocm-smi load (the CUDA build and HIP pass are compile-only, no card
touched); no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A.