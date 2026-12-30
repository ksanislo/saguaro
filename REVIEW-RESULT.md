Verdict: FIX-FIRST

# REVIEW-RESULT: hip-chat-ram-145 (re-review of the fix round against the plan's MEASURED ON MORTAR section)

`git diff a92f4194e794d8e3d26ba35692babc6e78ed9b9d..HEAD` (12 files, +1189/-268; HEAD `aa408a4162`) read
against `PLAN-hip-chat-ram-145.md` - including its "MEASURED ON MORTAR 12-30 ~04:12 PST (manager)" section
(`PLAN-hip-chat-ram-145.md:15-25`), which names itself binding on this review ("the review checks the fix
against THIS") - plus `REPORT-hip-chat-ram-145.md` and `FIX-REPORT.md`. Every gate re-executed here, CPU-only,
no card of any kind; logs under `scratch/review-145b/`.

The previous review's two FIX-FIRST findings and its four nits are all fixed and verified below (F1 `039afe52be`,
F2 `2c862e67b4`, N1 `f2d8479198`, N2 `e2f2b71556`, N3 `365a6b35d4`, N4 `655dde821a`). The verdict is FIX-FIRST
again on one ground: the plan's MEASURED ON MORTAR section - the manager's correction of step 1's analysis,
landing ~04:12 during the fix run - is addressed by no commit in the diff. Its "Wanted" items are required items
of the plan; four are missing or partial and one required check ((c)) was skipped by the coder. Per the brief a
missing required item is FIX-FIRST whatever the reason given. All grounds are coder-fixable inside the worktree,
so no `./BLOCKED.md`.

## FIX-FIRST findings (the MEASURED ON MORTAR section, PLAN-hip-chat-ram-145.md:15-25)

**MA - explanation (b) is not covered: after `unback()` nothing checks that the pages are really gone**
(`runtime/mem/src/part_memory_device.cpp:318-344`, `:390-409`). The plan: "after unback() check that the pages
are really gone (mincore on the range, a few pages, cheap) and treat 'still resident' as refused too"
(`PLAN-hip-chat-ram-145.md:22-23`). `unback()` trusts the unregister's rc and the madvise's rc and nothing
else; there is no `mincore` call anywhere in the seat (grep: only the test has one,
`runtime/conv/tests/store_hip_ram_test.cpp:31,207,215`). So if `hipHostUnregister` answers success while the
registration lives on - the plan's explanation (b), "deferred, or a neighbour piece's" - the retry list never
sees it, the figure drops, and the pages stay resident: this branch's own silent-retention signature through
the other explanation. The measurement says ~40 GiB resident against 26.6 GiB of live chats
(`ref/mortar-mappings.txt`); under (b) the current fix reports those give-backs as landed while the bytes are
still held. Fix shape: after the unregister + madvise, sample a few pages of the range with `mincore` while the
pointer is still mapped; still-resident pages go back onto `refused_` as refused (the retry should then
re-attempt both the unregister and the discard; the exact entry shape is the coder's call).

**MB - the probe cannot name (a) vs (b) in one card run** (`tools/card_tests/hip_chat_ram_probe.cpp`,
unchanged since `bd65080152`). The plan's Wanted: "the probe ... prints for register / GPU use / unregister /
madvise, after 0 and after 2 s: the unregister's answer, the madvise's answer, resident pages by mincore - so
one run on the card names the cause" (`PLAN-hip-chat-ram-145.md:24-25`). The probe prints this process's
`RssAnon` after each step (`hip_chat_ram_probe.cpp:84`) and each call's rc, but: no `mincore` anywhere; no
delayed (0 s / 2 s) sampling - every step reads `RssAnon` immediately. The branch's own ANALYSIS.md quotes the
QFN comment that the driver can fault discarded pages back in later (the KFD userptr restore, explanation (a));
a probe that samples only at t=0 cannot tell "the pages went and came back" from "the pages never went". Fix
shape: after each round's unregister + madvise, print the resident-page count by `mincore` at t=0 and again
after a 2 s sleep, alongside the two calls' answers - the whole round still < 1 minute at 20 x 2 GiB.

**MC - ANALYSIS.md's wrong claim is not corrected** (`scratch/hip-chat-ram-145/ANALYSIS.md:29`, and
`REPORT-hip-chat-ram-145.md:29-31`). The plan: "ANALYSIS.md's 'the in-place range path is dead' is wrong and
must be corrected" (`PLAN-hip-chat-ram-145.md:17-18`). `ANALYSIS.md:29` still reads "**On mortar the in-place
range path is dead**: ... on the RX 9070 XT the answer is 0 ...", and `:59` and `:94` repeat the dead-path
premise; the report restates it ("the seat's in-place host range is dead there"). The measurement
(`ref/mortar-mappings.txt`, sampled Wed Dec 30 04:13:17 PST 2026) says the opposite: `same_address()` is true
on mortar - 14 anonymous rw mappings of 11,272 / 11,596 MiB, fused multiples ~40 GiB resident, live chats
26.6 GiB. Both documents still tell the next reader that the path this branch fixes does not run on the card
where the problem was measured. Fix shape: correct the claim in ANALYSIS.md (and the report's restatement) to
the measured fact - the in-place ranges are alive on mortar - and restate the consequence: the seat's
`range_fit`/`unback` paths DO run on mortar, so (a) and (b) are the live questions, not a dead path.

**MD - the fake has no "unregister did nothing" shape** (`src/gpu/fake/gpu_fake.cpp:501-521`,
`src/gpu/fake/gpu_fake.hpp:94,191`). The plan's Wanted: "the fake card gets the shape 'after an unregister
that was refused or did nothing, discarded pages come back'" (`PLAN-hip-chat-ram-145.md:24`). The refusal half
exists (`fail_unreg_next`, `gpu_fake.cpp:505-509`), and the test's phase B pins that discarded pages come back
after the retry's unregister + madvise land (`store_hip_ram_test.cpp:207-215`). The "did nothing" half -
`hipHostUnregister` answers success while the registration lives on and the pages stay resident - is neither
in the fake nor testable. Without it, MA's fix (the mincore check) would land with no test pinning it: the
fake's unregister either refuses or erases the entry, so the "answered success but pages still resident" state
cannot be built. Fix shape: a knob so the call answers success while `host_allocs` keeps the entry (and the
pages stay dirty); a test shape asserting the seat keeps counting the bytes as refused until the pages actually
go.

**ME - the required check (c) was skipped by the coder** (`PLAN-hip-chat-ram-145.md:23`: "Also check (c) that
every leaving path calls range_fit(.., 0) at all for these parts"). Neither `REPORT-hip-chat-ram-145.md` nor
`FIX-REPORT.md` answers it. The reviewer checked it here (below): it holds in this tree - but a required check
the coder skipped and the review had to do is a conformance gap; the report owes the answer in one line. Note
the plan's two higher line references (`store.cpp:2797, 2920`) are not release paths in this worktree
(store.cpp is 2830 lines; `:2797` is the exit-save wait loop, `:2920` is past the end) - the plan was written
against the manager's tree; the reviewer verified the actual leaving paths instead.

### The (c) check, done by the reviewer (for the report to adopt)

Every leaving path for a run-cell (in-place) part reaches `range_fit(base, 0)`:

- `Store::release_region` (`runtime/conv/src/store.cpp:549-555`): `if (reg.base && reg.run_cells > 0) (void)
  mem_.range_fit(reg.base, 0);` - the give-back gate.
- `Store::release_kept` (`runtime/conv/src/store.cpp:1288-1296`): the same gate on each kept part.
- Both are the funnel of every leaving path: `free_views` (`store.cpp:504`), `to_file` (`:2694`), `forget`
  (`:2568`), `~Store` (`:237`), `lose` (`:2730`), `drop` (`:2577`), `drop_unsafe` (`:2682`) all release
  regions/kept parts through these two.
- `QuietMemory::range_fit`'s busy() deferral (`r.gone = true`,
  `runtime/mem/include/saguaro/mem/quiet_memory.hpp:42`) does not lose the give-back: `give()` (`:142`),
  `let_go()` (`:83`) and `~QuietMemory` (`:20`) resolve every `gone` range with the deferred `range_fit(p, 0)`.
- The seat's own `range_close` runs `range_fit(p, 0)` before the munmap
  (`runtime/mem/src/part_memory_device.cpp:158-182`), so a closing range gives its parts back before the pages
  go.
- The writer thread never releases ranges (it only reaches `copy()`); the file-write copies are malloc'd
  blocks, not range parts.

## What the fix round got right (verified here, against the previous review)

- F1 (`039afe52be`): the refused unregister's entry carries the discard
  (`part_memory_device.cpp:335` `refuse(at, bytes, true, true)`), and `retry_refused()` madvises only after
  the unregister lands (`:394-397`). The plan's explanation (a) - "a retried unregister must be followed by
  the discard" (`PLAN-hip-chat-ram-145.md:21-22`) - is covered, and the test pins it.
- F2 (`2c862e67b4`): `drop_refused_in(r.va, r.va_bytes)` reconciles `refused_` against the range's span before
  both munmaps (`part_memory_device.cpp:134`, `:182`); the destructor's close-all (`:67-72`) drops every live
  entry, so the figure cannot stay inflated past a range's life. Verified: every refused entry is inside a live
  range's span (the probe's entry at the range being opened; unback's entry inside an open range), so no entry
  outlives its range.
- N1 (`f2d8479198`): `giveback_refusals.hpp` ends with a newline. N2 (`e2f2b71556`): `refusal_said`'s `s.err`
  resets with the window (`part_memory_device.cpp:60-61`). N3 (`365a6b35d4`): the report's HIP gate now says
  "rc 0 with the two pre-existing warnings named" - verified against the base (the bare `cudaSetDevice(dev);`
  is at `a92f4194e7`'s `:56`, the bare `cudaGetLastError();` at `:176`/`:214`) and a fresh three-entry run
  (warnings at `:92`, `:257`). N4 (`655dde821a`): the test's phase B refuses a chat piece's unregister on the
  seat's own range paths and pins the discard with `mincore` (`store_hip_ram_test.cpp:207-215`), plus a second
  round with two refusals pinning F2's closed-range shape.
- The test's phase B runs the mortar-matching shape (default fake: the range grows in place, `same_address()`
  true); phase A's disjoint shape (the 200-chat run) is what plan step 3's literal words ask for ("no growth
  in place") but contradicts the measurement - noted under the table, not a finding, since the plan names both.

## What I re-ran here (no card of any kind; logs under `scratch/review-145b/`)

- HIP syntax of the changed files, through `scratch/hip-syntax/configure/compile_commands.json` (754 entries;
  the 3 entries carrying a changed file: `part_memory_device.cpp` x2, `host_main.cpp` x1), `-fsyntax-only` per
  entry, full sweep NOT run: rc 0, only the two pre-existing `-Wunused-result` warnings at
  `part_memory_device.cpp:92`, `:257` (`hip_syntax.log`). The probe's HIP branch (not in the database):
  `clang++ -fsyntax-only -x hip -nogpulib -std=c++20 -I$ROCM/include` - rc 0 (`probe_hip.log`).
- CUDA build of the touched targets: removed the two touched objects, `nice -n 10 ninja -C scratch/build-cuda
  saguaro-model -j 6` - rc 0, 4 steps, zero warnings; the compile line verified to carry
  `-isystem /usr/local/cuda-13.1/targets/x86_64-linux/include` and `-DNEMOCHONK_BACKEND_CUDA=1`
  (`cuda_build.log`). The probe's CUDA branch: `/usr/local/cuda-13.1/bin/nvcc -O2 -x cu -c` - rc 0, object
  only, never run (`probe_cuda.log`).
- CPU build (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`) after touching the four changed sources/
  headers: rc 0, 55 targets, zero warnings (`cpu_build.log`).
- Test modules one at a time, as the plan names: `ctest -R "^store_hip_ram_test$"` Passed (0.10 s);
  `"^store_stress_test$"` Passed (21.05 s); `"^host_place_test$"` Passed (3 tests). The full ctest at this tip
  was run by the coder's fix run (281/293, no red - the 12 Not Run are the pre-existing `EXCLUDE_FROM_ALL`
  set); the named modules above are this branch's test surface, re-run here.
- No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; the probe was compiled, never run.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Find the holder: park->leave trace, unback()'s results checked, HIP differences stated | done (`5e009394bb`) but the plan's MEASURED section says its central claim is wrong and must be corrected - missing (MC) |
| 2 | Every refused give-back said once in words with its size, rate-limited; the ledger names the holder | done (`17f0832b91`; N2's errno fix `e2f2b71556`) |
| 3 | Fix what the code shows + fake-card test (200 chats, bytes return) | partial: F1/F2 fixed and verified (`039afe52be`, `2c862e67b4`, test `655dde821a`); the MEASURED section's (b) and the "did nothing" fake shape missing (MA, MD) |
| 4 | Card probe, not run | partial: delivered (`bd65080152`), both branches compile; the MEASURED print list (mincore, 0 s / 2 s) missing (MB) |
| M | MEASURED: ANALYSIS.md's "the in-place range path is dead" corrected | missing (MC) |
| M | MEASURED: the fix covers (a) - retried unregister followed by the discard | done (`039afe52be`) |
| M | MEASURED: the fix covers (b) - mincore check after unback(), "still resident" treated as refused | missing (MA) |
| M | MEASURED: check (c) - every leaving path calls range_fit(.., 0) | missing from the coder's report; verified by the reviewer, holds (above) |
| M | MEASURED: the fake's "refused or did nothing" shape | partial: refusal done and pinned; "did nothing" missing (MD) |
| M | MEASURED: the probe prints answers + mincore after 0 and 2 s | missing (MB) |
| - | CPU build + ctest | done, re-run green here (above) |
| - | HIP syntax of the changed files | done, rc 0 x3 here (above) |
| - | CUDA build | done, rc 0 here (above) |
| - | One commit per step | done (11 commits, no forbidden trailers) |
| - | REPORT-hip-chat-ram-145.md | done (`75c8e54aef`; the fix round's report `aa408a4162`) |

Phase A of the test models `same_address() == 0` (the disjoint fake), which the measurement says is not
mortar's shape; phase B is the mortar-matching shape. The plan names both (step 3's "no growth in place" and
the MEASURED section's correction), so this is noted, not required to change - but the (b) shape (MD) would
need a third fake knob regardless.

## Nits (fix in the same round; not the verdict's ground)

- NA `runtime/mem/src/part_memory_device.cpp:390-409` - `retry_refused()` does not clear `q.unreg` once the
  unregister lands: if the follow-up `madvise(MADV_DONTNEED)` fails, the entry stays with `unreg=true`, and
  every later retry calls `unregister_host` on the now-unregistered pointer - which errors on a real driver
  and on the fake (`gpu_fake.cpp:509-513`, `kErrorInvalidValue` for a pointer not in `host_allocs`) - so the
  discard is never retried and the give-back can never land until the range's munmap (`drop_refused_in`). A
  transient madvise failure becomes permanent retention, the exact failure class this branch fights.
  Reachable only when `madvise` fails on a valid range (rare), hence a nit. Fix shape: once the unregister
  succeeds, set `q.unreg = false` so the discard retries on its own.

## D-069, locks, threads, generated files, paths, secrets

- D-069: no decision by card product name in the fix round - the fake's shapes key on behaviour, the seat keys
  on the probe's answer; the RX 9070 XT names are documentation. Clean.
- Behaviour with the change inert: the fake's knobs default off (`gpu_fake.hpp:94`, `gpu_fake.cpp:67`);
  `retry_refused()`/`drop_refused_in()` on an empty list are no-ops; the ledger's only unconditional change is
  the column the plan requires. No new `SAGUARO_*` read in the diff.
- Locks/threads: unchanged from the previous review's verification - `refused_`/`ranges_`/`same_` on the
  seat's single-owner rule; the writer thread only reaches `copy()`; `retry_refused` runs holding no seat
  lock; the fake's `mtx()` taken alone inside `host_unregister`; each refusal line one glibc-locked
  `fprintf(stderr, ...)`. The fix round adds no lock and no new cross-thread share (the figure stays one
  process-wide relaxed atomic, `app/model_host/host_ram.hpp:89`).
- Generated files: `serve/qfn_engine.py` untouched (the diff has no `serve/` file).
- Paths/secrets: the probe reads its own `/proc/self/status` only; no secret, no path outside the repo but the
  sanctioned toolchains.

Rules checked: ref/RULES.md (plans/arch-next/SPEC-saguaro.md is not in this worktree; the report's precedent) -
the test removes the file it creates (`HIP_RAM_TEST_LOG` under the build tree); builds at <= 6 jobs under
`nice -n 10`; no card of any kind; the full HIP sweep not run here (the integration runs it once); nothing
pushed (the manager's job); no secrets; no `git add -A`; REVIEW-RESULT.md the only file written and committed.

## Card runs the manager still owes (unchanged in kind, changed in timing)

1. The probe on mortar - owed, but AFTER MB lands: the current probe cannot name (a) vs (b) in one run (no
   mincore, no 0 s / 2 s sampling), so running it now would burn a card slot without settling the question.
2. The engine's ledger on mortar with the branch: `other` no longer climbs by a chat's share after "the least
   recently used leaves it"; watch the `[mem] a give-back was refused` line and the new "the give-backs
   refused" column. Under MA's fix, a "successful but still resident" unregister shows up in that column
   instead of vanishing.
3. The device card tests (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real card.

The re-run owed after the fix round: `store_hip_ram_test` (with the (b) shape's test, MD), the three gates
above, and the probe re-verified at syntax level; no card work before MB lands.

REVIEW-RESULT.md the only file written (and committed, named-path past the shared git-dir exclude, the standing
pattern); no code edited; logs under `scratch/review-145b/`; relative paths only; no `cd` out, no `git stash`,
no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; no Co-Authored-By/Claude-Session/
Assisted-by lines; nothing pushed; review_lint OK.