# FIX-REPORT - P124y2: every REVIEW-RESULT.md finding, to its fix or its reason

Branch `saguaro/q1-p124y2-park-fallback`, base `5aeb144a6` + the review commit `76278dc04`. Work committed
per step; commits in order: `a664c4b79` (step 1, REPORT), `b1f4b8150` (step 2, fix + test), `c1fcabb0e`
(step 2 follow-up, test comment accuracy), `3a0bb7748`/`92b701fca`/`07d24bd8e`/`6bccadd08` (nits 5-8, one
commit each), then this file. Step 3 (build) produces no tracked file; its proof is quoted below.
The full ownership trace this report points at is in `REPORT-p124y2-park-fallback.md`.

## HIGH

**HIGH-1 - "Step 1 undelivered; the MANAGER proof requirement unmet."** FIXED.
`REPORT-p124y2-park-fallback.md` (commit `a664c4b79`) delivers the line-by-line trace of the refused-adopt ->
fresh-capture path the plan and the review ask for (generate.cpp:11410-11463, conversation_state.cpp:426-488,
conversation_snapshot.cpp:149-231/272-316, the park-block pool, the session-dir writer, the pool trim), naming
who owns the turn capture at every edge (writer job session_dir.cpp:375->:452, park frame's `turn_cap`
generate.cpp:11300-11301, hold cleared at :11308, strong since b3166e0ff), what is freed when (capture segments
reach the pool only after the last of those two references drops; the trim at :18972/:19017 runs on the serve
thread and only pops the pool's `free` list), and the answer to each of the plan's four questions (size/length
pair: one `layout()`; async writers: none outlive the call - threaded copies join, the runtime fallback syncs
per copy; std::function/vtable in buffers: none). The proof of the DEFECT the branch fixes is on file: the
retain() probe, re-run this session both ways (see Verification).

**HIGH-2 - "The delivered fix cannot explain the crash it hunts."** FIXED AS THE REVIEW DEFINES THE OBLIGATION:
the owed report over :11410-11463 and conversation_snapshot.cpp:200-231 now exists, and it does NOT overclaim -
it records what the delivered retain()/`external_kv` hardening proves (a cache that stores bytes it must own:
pre-fix `retain(alias...)` retained 8580 bytes, re-demonstrated at runtime this session) and what it does not:
the crashing park was a slot park with `reuse` never consulted (`reused_kv_bytes=0`, generate.cpp:11285), so the
refusal is defense-in-depth, not the crash cause. The trace section walks every candidate in the 28 ms window
and accounts it clean, so the report names the remaining suspect the same log hands it - crash 1's own
`qsa_follow_trim` stack and 5aeb144a6's words "unmapping through a stale state is also a heap-corruption path" -
and makes it falsifiable: rerun mortar with `SAGUARO_KV_VRAM_ELASTIC=0` (kills `g_follow_live`, hence every
follow grow/trim) and compare. No 'fix' here disables the park, the turn save or the adopt.

**HIGH-3 - "Uncommitted work + stale step-3 build."** FIXED.
Everything is committed per step (nothing of this task remains in the working tree; `git status` clean at the
end). The step-3 engine was built FRESH, after every final source edit, in a NEW dir per the plan:
`tools/qfn/build.sh scratch/build-p124y2f` -> `QFN BUILD OK 6bccadd08 -> scratch/build-p124y2f`,
180/180 targets, CUDA arch 75 (`Strata: CUDA enabled, arch 75`, nvcc 13.1.115), no GPU run. Binary
`scratch/build-p124y2f/saguaro-qfn` mtime 06:56:58, newer than every source it compiles
(generate.cpp 06:43:34, conversation_cache.hpp 04:32:32). The build log's 253 warning lines contain exactly one
in a file this branch touches - `generate.cpp:16253 unused variable 'w'`, introduced by `e082cb94a` long before
this branch, not a nit-edit artifact. (The one source edit after the build, `c1fcabb0e`, is a comment in the
test file, which is not part of the built targets.)

## MEDIUM

**MEDIUM-4 - "The test cannot 'fail before it' as a test."** FIXED (commit `b1f4b8150`, comment wording
follow-up `c1fcabb0e`). The block's retain-refusal assertions stand on the long-standing API only
(`retain`/`retained_bytes`/`take_reuse`), and the direct `external_kv` probes ride a dependent name through
`has_external_kv`/`std::enable_if` (a function template, so the pre-fix header instantiates the no-op overload
- a plain `if constexpr` would still name-resolve and fail to compile). Revert-tested BOTH ways this session:
against the pre-fix header (the step-2-parent `git show` of conversation_cache.hpp, overlaid at
scratch/p124y2/preinc) the module COMPILES and fails
at runtime - `FAIL: PLAN-p124y2: an adopted (alias) K/V is never retained as the next park's reuse prefix`,
exit 1, the 8580-byte behavior the scratch probe showed - and post-fix it prints `4818 checks passed`. The
pin now survives a revert test.

## LOW / nits

**LOW-5 - comment/code mismatch (vl_publish_slots).** FIXED (`3a0bb7748`): the comment now says the publish is
the `g_vl_slot_backed` stores at the head of `batch_stat_line`, run every batch window ahead of that line's
one-second gate (freshness, not the print's rate). No such function name remains.

**LOW-6 - publish loop not gated on VramLive.** FIXED (`92b701fca`): the loop is wrapped in
`if (strata::program::vram_report_s() > 0)` - the same rule the beat itself obeys (generate.cpp:13421) - so an
engine with VramLive OFF no longer walks every slot's SessionStates through `session_slot_backed` per window.
With VramLive ON the behavior is byte-identical (same stores, same order, same thread).

**LOW-7 - fatal-handler caveats.** FIXED (`07d24bd8e`): the comment now states that backtrace()/snprintf are
not formally async-signal-safe (only backtrace_symbols_fd is), that without a sigaltstack a stack-overflow
SIGSEGV prints nothing, and that a handler faulting on a corrupted stack dies by the kernel's hand - so a
missing or 3-frame trace is evidence about the damage itself.

**LOW-8 - external_kv clone at the restore site.** FIXED (`6bccadd08`): the guard at generate.cpp:20705-20715
now calls `strata::core::ConversationCache::external_kv` for the first stage's `kv` and each stage image's
(same truth table as the removed lambda: every layer, all five buffers), so the site and the cache cannot drift;
`retain()`'s own refusal stays behind it. No generated file is involved: `engines/qfn/serve/server.py` and
`serve/qfn_engine.py` are untouched in every commit, so no extractor run was owed (same finding as the review's
GREEN section).

**LOW-9 - the three in-range commits carry no unit tests.** NOT FIXED, ON PURPOSE: the review itself marks
this informational - the plan demanded a unit test only for step 2, and the three commits (signal trace,
VramLive atomics, host-only trim) were reviewed sound with byte-identical OFF paths. The pure decision this
branch changes is executed by the step-2 block; the parked/publish paths need CUDA and the plan forbids GPU
runs. No test was invented that would not run GPU code.

## Verification (plan-named module only, one at a time, no GPU)

1. `conversation_cache_test` post-fix, native (g++ -std=c++20, engines/qfn/include): `4818 checks passed`.
2. Same module, `-fsanitize=address,undefined`: `4818 checks passed`, exit 0, no ASan/UBSan report
   (`ASAN_OPTIONS=detect_leaks=0`). With LeakSanitizer ON it still reports ~160 MiB in 10 x 16 MiB pool blocks -
   the pre-existing SAGUARO_PARK_POOL_MIB static pool holding its blocks at exit by design
   (conversation_buffer.hpp:24-58), matching the review's GREEN note.
3. Pre-fix revert test (MEDIUM-4): compile against the pre-fix header overlay - compiles clean, fails at
   runtime with the retain-refusal line, exit 1.
4. Step-3 build as quoted under HIGH-3.

## Note on the tree

At 06:48:56 - between my step-2 commit (06:40) and the nit commits (06:46) / build start (06:50) - a four-line
comment about MEDIUM-4 appeared in `conversation_cache_test.cpp` that no command of mine wrote in that window
(`git status` shows it as worktree-only; file mtime 06:48:56). Its first clauses are true of the committed
design, but "the scan below is a local copy of the cache's own" describes a different solution; commit
`c1fcabb0e` replaced it with wording that matches the enable_if design and re-ran the verification above.
Nothing else in the tree differs from the commits described here; `git status` is clean and
`serve/qfn_engine.py` was never touched.
