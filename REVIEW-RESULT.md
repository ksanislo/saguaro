# REVIEW-RESULT - bl3: GLM background slot saves (SAGUARO_GLM_SLOT_FAST) on by default

**MERGE-WITH-NITS** - no blocking finding.

Reviewed `git diff d9c95b3bcfde0182e96b855e4717aac6f5fe00f1..HEAD` (4 commits: 0b27e805c the flip + audit,
4f93fb577 the writer's queue moved to its own header + the host test, 3d307f848 the docs, cafe557d1 the REPORT)
against PLAN-bl3-glm-slot-fast-on.md and REPORT-bl3-glm-slot-fast-on.md. Five nits, all non-blocking; the
manager's card batch stands as the report leaves it.

## What was verified

**The flip and the feature-OFF path.** `slot_fast_on()` (src/core/glm_fast_path.cu:9628) is now
`v == nullptr || std::atoi(v) != 0` - on unless `=0`, the house default-on spelling. With the feature OFF the
paths are the base's: generate.cpp's `slot_put` takes its inline branch at the unchanged gate
(src/program/generate.cpp:1720, the file absent from the diff), `slot_load`'s two fast branches are gated on
`slot_fast_on()` (glm_fast_path.cu:10101 and :10352 - both false at `=0`, so the image is never taken and the
original read runs), and `g_pin_fb` / the reworded fast-save line are reachable only from `slot_save_bg` and the
fast `slot_load`, never at `=0`. The `wait`/`cancel`/`flush`/`failures` calls generate.cpp makes on the writer
are unchanged from the base (they were already unconditional there).

**The audit, against the code.** (a) The elastic-release safety claim holds in shape: `slot_copy_run`
synchronizes each part's compute stream before its first copy (glm_fast_path.cu:9768-9769) and joins every
part's thread before returning (:9816), `slot_save_bg` pushes the job only after `slot_image` has returned
(:9949-9955), and the detach's `kv_pinned_release` runs after `slot_save_bg` has returned
(generate.cpp:1744, inside `slot_put`; the detached call sites at :2087/:3731/:3774/:5511/:5515 are each
followed by `seq_release` - :3734/:3777 - or end the run). The background writer touches nothing but the job's
host image, the files and `after()` (the .meta), so a release running alongside it has nothing of the slot's in
flight; `seq_release`'s `cudaDeviceSynchronize` (glm_multi.cu:994, :1009/:1018/:1053) stands over what remains,
as the commit message says. (b) The pinned fallback is real - `hostbuf_get` returns a malloc'd buffer where
`cudaHostAlloc` fails or the budget is past (glm_fast_path.cu:9644-9674) - and is now counted (`g_pin_fb`,
:9643, named in the fast save's line at :9956-9958). (c) The exit: `SlotFlush` (generate.cpp:1508-1510) ->
`slot_flush` drains the queue; the queue cap comment says so (glm_fast_path.cu:9844-9846); the server's 50 s
quit is at serve/server.py:2784 (verified); a failed write is reported by `slot_reap`
(generate.cpp:1639-1646). The report's OQ3 line-cite drift is real and the cited current positions check out.

**The queue move is byte-faithful.** The removed struct (base glm_fast_path.cu:9823-9951) compared line by
line against src/core/glm_slot_writer.hpp: `admit`/`push`/`is_pending`/`wait`/`cancel`/`flush`/`failures`/`run`
and the destructor are unchanged; `done()`'s `hostbuf_put(j->buf)` became `Release(j->buf)` with the engine's
alias `SlotWriterQ<HostBuf, &hostbuf_put>` (glm_fast_path.cu:9829); `run()`'s inline fopen/fwrite/fclose became
`default_write` (glm_slot_writer.hpp:120-126), the same expression with the same polarity (fopen fail -> false,
fwrite whole AND fclose 0). The `write` member is reassigned by no one in the engine and by the test only
before `push` (thread creation is the happens-before edge); `run()` reads `j->cancelled` only after re-taking
`mu`, which `cancel()` writes under. `pinned` is copied out of the job before the move
(glm_fast_path.cu:9954-9955), and nothing in `slot_save_bg` touches the job after `push`. The include sits
before `namespace maya::core` opens (glm_fast_path.cu:19 vs :143) and the alias is inside the anonymous
namespace, as before.

**The test exercises the change.** tests/glm_slot_writer_test.cpp drives the same template the engine
instantiates, with the default write step in scenarios 1/2/6/7 (files whole, renamed, ordered; `after()` on the
writer's thread in order) and the gated step for the two cancel shapes, the failed write and commit (the list
leaves once through `failures()`), and `admit` under a 1 MB cap (env set before the first admit - the static
cap initializes there; scenarios 1-6 never call `admit`). The gates make every CHECK deterministic (the writer
is provably inside the held job before the cancel/admit under test); CHECK ends the run at once via `_Exit` so
a held gate cannot hang the destructors. Registered beside glm_memory_test (CMakeLists.txt:1771-1778, host
only, no engine link, TIMEOUT 120), inside the same `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` block its
neighbours are in; `Threads::Threads` is found earlier on every path that reaches it (the top-level
`find_package(Threads REQUIRED)` at CMakeLists.txt:439 under `if(MAYA_BUILD_TESTS)`, and :542/:557), as the
same section's mm3/ik2/ling targets already rely on.

**Docs.** The SETTINGS.md row sits beside `SAGUARO_GLM_SLOTS` and its numbers match the code (PIN_MB 4096,
QUEUE_MB 8192, `0` = inline as before); DIVERGENCE item 10 (docs/DIVERGENCE.md:79-90) keeps the audit with the
flip; the CHANGELOG 1.3.4 bullet matches. tools/test_settings_doc.py cannot be broken by an added row (it
checks only that names serve/ reads are documented, the TEST_ONLY exemptions, and the ENGINE_CHECKED list -
no extra-row check), as the report claims. The ref/ROLLBACK.md / ref/PERF-LEDGER.md cites are to the excluded
local ref/ tree, the base's own convention.

**Hygiene.** serve/qfn_engine.py and engines/ are absent from the diff (nothing to re-extract); no paths
outside the repo and no secrets in the diff (the ref/ cites above are prose in docs, the house pattern); no
attribution trailers on any of the 4 commits; each commit stages only its own files; the working tree is clean.
The REPORT commit against the plan's "never commit REPORT/PLAN" is the disclosed, demonstrated house way (the
file is force-added past the shared exclude, as bl1's and the sibling reviews' were). PLAN-bl3 stays untracked.

## Findings

### Nits (non-blocking)

1. **`g_pin_fb` conflates "the pin failed" with "the image is past the pin budget"** -
   src/core/glm_fast_path.cu:9657-9674. When one image alone exceeds `SAGUARO_GLM_SLOT_FAST_PIN_MB`, the
   `if (g_pin_total + bytes <= cap)` at :9664 is false after the idle buffers are freed, `cudaHostAlloc` is
   never attempted, and control still falls through to `++g_pin_fb` (:9673). The counter's comment (:9641-9642)
   and the fast save's line ("N malloc'd where the pin failed", :9958) then attribute a budget decision to a
   pin failure (WSL's ~1 GB cap, HIP). Reachable with a single image past 4 GB at defaults. Log-label only -
   the bytes and the fallback are right; a separate count or a reword ("malloc'd: N past the pin budget, M
   where the pin failed") would make the line exact.
2. **The two new files lack the tree's trailing newline** - src/core/glm_slot_writer.hpp:181 and
   tests/glm_slot_writer_test.cpp:282 (git prints "\ No newline at end of file" for both; every file sampled
   in the tree ends in \n; REPORT-bl3-glm-slot-fast-on.md:124 too). The sibling reviews flagged the same.
3. **The report's full-build warning claim overstates** - REPORT-bl3-glm-slot-fast-on.md:81 says "the only
   warnings are the two pre-existing ones above", but scratch/build-bl3.log also carries pre-existing warnings
   in files the diff does not touch: weights.cpp:144 (x10, -Wformat), generate.cpp:1607/1683/1740
   (-Wmissing-field-initializers; the file is byte-identical to the base), s2_gemv_quads.cu:31, glm_ffn.cu:11,
   shared_expert.cu:71, glm_fast.cu:6764 (x2), and glm_fast_path.cu(5551) twice. The substance holds - no
   warning is on a touched line, and the two named ones (w_rq :5551, unused g :10388 = base :10503, both
   outside every hunk) are pre-existing - but "the only warnings" is true of the standalone glm_fast_path.cu
   compile (REPORT:79), not of the full build log.
4. **A comment drops the address-of** - CMakeLists.txt:1773 says "SlotWriterQ<HostBuf, hostbuf_put>"; the
   alias is `SlotWriterQ<HostBuf, &hostbuf_put>` (glm_fast_path.cu:9829, and glm_slot_writer.hpp:5-8 says the
   same with the &). Cosmetic.
5. **The test dies opaquely on a bad TMPDIR** - tests/glm_slot_writer_test.cpp:92-94: `temp_directory_path()`
   throws on a TMPDIR that does not exist relative to the test's CWD (the build dir under ctest), so
   `TMPDIR=scratch/tmp ctest --test-dir scratch/build-bl3 ...` ends in an uncaught
   `std::filesystem_error` / "Subprocess aborted" with no hint (hit here on the first run; an absolute
   TMPDIR or no TMPDIR both work, and the header documents the house way). Creating the directory or printing
   the path on failure would turn that into a readable message. Not a defect of the change - the plan's run
   and the report's both pass - but the failure mode is confusing for the next runner.

### Observations (no action asked)

- The `write` member being public and mutable is the test seam; the engine never reassigns it, and the
  destructor's drain-then-stop-then-join is the base's shape (an in-flight job finishes before the join).
- FEATURES.md's contract-table cell left stale is disclosed (REPORT OQ1) and right: the table is a pinned
  audit record. The int-133 adjacency (OQ2) is a real merge-time look - with the flip, a stock GLM exit save
  IS a background write, which is exactly what 464934749's estimate reads.
- The admit comment's "~8 s at ~1 GB/s inside the 50 s quit" is an estimate with margin; note `admit` always
  admits one image into an empty queue however big (glm_slot_writer.hpp:56), so a single image past
  `_QUEUE_MB` is held unbounded - the same as the base, and past any plausible GLM image.

## Tests re-run here (CPU-only, one at a time, nothing GPU)

| Check | Result |
|---|---|
| `cmake --build scratch/build-bl3 --target glm_slot_writer_test` | "ninja: no work to do" - the binary is current at HEAD |
| `ctest --test-dir scratch/build-bl3 -R glm_slot_writer_test --output-on-failure`, TMPDIR=$PWD/scratch/tmp | **Passed** 1/1 (0.14 s), then 3 more runs, 4/4 green (the first attempt with a relative TMPDIR aborted - finding 5) |
| `g++ -std=c++20 -Wall -Wextra -Isrc/core tests/glm_slot_writer_test.cpp -pthread` standalone, then a run | clean (zero warnings), ok |
| `python3 tools/check_hip_compat.py` | ok (exit 0; the script's own pre-existing SyntaxWarning, as the report says) |
| The build tree's own log re-read (scratch/build-bl3.log, 132/132 steps) | the warnings enumerated in finding 3; the binary saguaro-glm is 97,844,296 B = the report's 97.8 MB, sm_75 |

No engine run, no CUDA/HIP binary run, no nvidia-smi - per the run rule.

## GPU items left to the manager (the plan's CARD BATCH; the report's list, verified as stated)

Stock-setup GLM config **without** SAGUARO_GLM_SLOT_FAST (unset - that is the point of the flip):

1. Three conversations swapped in and out (saves + takes): the "glm slots" lines read as the fast path
   ("fast save ... the file is written in the background", "fast save written in the background: X GB in Y s",
   "fast take ..."), no inline-save stall between conversations; the take's wait behaves as before.
2. A restart with SAGUARO_GLM_SLOT_KEEP=1 and a restore: the kept conversation comes back from its slot and
   its greedy answer equals the unbroken run's.
3. A quit with a save queued logs "glm slots: waited X s at exit for N background write(s), Y GB" (or nothing
   when empty) and the files are whole after the restart.
4. On a WSL or HIP rig: the pin fallback's line ("pageable image, double-buffered; N malloc'd where the pin
   failed" where cudaHostAlloc fails) and the saves still come back exact.
5. Worth adding from this review: an image past `SAGUARO_GLM_SLOT_FAST_PIN_MB` (if the batch has a big enough
   conversation) to see which label finding 1's count carries, and the `=0` opt-out A/B - the flip's only
   OFF-side guard is the card batch's, no test pins the default.

REVIEW-RESULT.md force-added past the shared info/exclude that names this file, the house way (precedent
a3e92a913, 9f3831ac2, 37e264668).