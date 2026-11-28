# P124y2 review (local agent, read-only) - re-review of 5aeb144a6..HEAD (9 commits, 326e09e8a tip)

MERGE-WITH-NITS - every plan step is now in the tree and verified at HEAD: the line-by-line ownership
trace is on file and I re-walked it in the code (it holds); the delivered fix is the smallest correct
change, production-unreachable by construction (its only caller already gates on the same predicate),
and it disables none of the park, the turn save or the adopt; the new test really fails pre-fix at
runtime and passes post-fix native AND under ASan/UBSan - all three ways re-run here; the step-3 sm_75
build postdates every source edit; `serve/qfn_engine.py` is untouched and still byte-identical to a
fresh extractor run. Three wording nits remain, all in the report prose, no code change wanted.

## Findings (by severity - all LOW, none blocks)

1. LOW - `REPORT-p124y2-park-fallback.md:146-147` mis-states the mechanism of its own decisive
   experiment. `SAGUARO_KV_VRAM_ELASTIC=0` drops `g_vram_follow` (`qsa_set_vram_elastic`,
   engines/qfn/src/core/layer.cpp:2100-2105), NOT `g_follow_live` (layer.cpp:694), which only the
   load's fallback lowers (`qsa_vram_follow_off` called at
   engines/qfn/src/program/generate.cpp:7298). The conclusion is still right - with
   `qsa_vram_follow_wanted()` false (layer.cpp:1817-1823) no follow pool is built and
   `s.scores_elastic` stays -1 (engines/qfn/src/core/session.cpp:143-148), so `qsa_follow_trim` /
   `qsa_scores_trim` return at their handle checks (layer.cpp:1890-1891, 2038-2039) and the suspect
   VMM unmap family can never run - but the sentence says the wrong flag does it. One-line wording fix.

2. LOW - `REPORT-p124y2-park-fallback.md:6` ("Line numbers are this branch's tip") is stale for
   generate.cpp: the four nit commits (`3a0bb7748`, `92b701fca`, `07d24bd8e`, `6bccadd08`) shifted
   that file +3..+6 lines after the report was committed at `a664c4b79`. E.g. the `turn_cap` strong
   copy cited :11300-11301 is generate.cpp:11303-11304 at HEAD, `adopt_clear` :11308 is :11311, the
   "saving slot N's conversation" line :16326 is :16332, the pool trims :18972/:19017 are
   :18978/:19023, the M1 re-admit :11425-11431 is :11428-11434. Every substantive claim re-verified
   here at the drifted lines. Other files' citations (session_dir.cpp, conversation_state.cpp,
   conversation_snapshot.cpp, conversation_buffer.hpp, conversation_copy.hpp) are exact. Re-anchor or
   say "as of `a664c4b79`".

3. LOW - `REPORT-p124y2-park-fallback.md:121-123` says the retained alias is "RAM the budget does not
   see until the park". Not exactly: an alias counts its own bytes (`ConversationBuffer::bytes()`
   returns `charge_` for external buffers, engines/qfn/include/strata/core/conversation_buffer.hpp:141-146,
   :100-105), and `retain()`'s budget check counts them (conversation_cache.hpp:298). What the budget
   does not see is the REST of the pinned `SessionLogTurn` the alias drags along via `keep_`
   (conversation_buffer.hpp:342) - the capture's other parts - and the view case, which charges 0.
   The defect stands; the sentence overstates which bytes go uncounted.

## What I verified (file:line at HEAD)

- MANAGER requirement - ownership trace, re-walked line by line, holds. Both strong owners of the
  turn capture: writer job (`turn_write` moves it in at
  engines/qfn/src/core/session_dir.cpp:375, saves `*j.turn` at :422 with `mu_` unlocked :413-424,
  `j` dies at :452) and the park frame's copy (generate.cpp:11303-11304; `hold.adopt_clear()` at
  :11311 drops only the hold; HELD STRONG comment generate.cpp:11103-11107). The refusal publishes
  nothing partial: `conversation_snapshot_from_capture` validates before it assigns
  (`image = std::move(captured)` only on success, engines/qfn/src/core/conversation_state.cpp:485;
  the crash log's refusal at :478-479), and the caller re-clears (`image = {}`, generate.cpp:11419)
  before the fresh capture at :11442. The alias pins the capture (`keep_`, conversation_state.cpp:480,
  conversation_buffer.hpp:342). The pool's take/give/trim are all under one mutex
  (conversation_buffer.hpp:42-77) and both trim sites run only in `park_tick` on the serve thread
  (generate.cpp:18978, :19023). No async writer outlives the call: threaded memcpys join inside
  (conversation_snapshot.cpp:196) and only run on both-host ends (:128-136, :157-158, :206/:219);
  the park path uses the per-copy-syncing `copy_nonblocking` (conversation_copy.hpp:124-137, never
  `queued`); checkpoint copies thread into distinct pre-sized slots and join
  (conversation_copy.hpp:245-267). No `std::function`/vtable rides freed or copied bytes:
  `SessionLogTurn` is shared_ptrs + PODs + owned buffers (session_log.hpp:50-68), and the only
  `std::function`s (`SessionKvSource::read`, wrapped at generate.cpp:11154-11160) die inside
  `turn_capture`. An attempted-then-refused adopt gets no host running state (generate.cpp:11309-11310,
  :11440-11441), matching the report.
- The fix (step 2). `ConversationCache::external_kv` + the refusal:
  engines/qfn/include/strata/core/conversation_cache.hpp:276-281, :290-299 (refuse at :293-295, after
  `reuse_ = {}`, so nothing partial can stand). Smallest correct change; refused buffers are never
  moved-from (caller keeps them whole - no leak, no double free). Pre-fix the danger was real, not
  theoretical: the next capture continues into `reuse_` and an external part survives only because
  `resize()` copies it first (`own()`, conversation_buffer.hpp:165-166, :200-201, :301-311) - reading
  through a view whose file the writer may rewrite, or pinning a whole capture the budget undercounts.
  Production behaviour is unchanged whether the feature is ON or OFF: the only production `retain()`
  (generate.cpp:20722) is gated by the same predicate at :20716-20718 (`SAGUARO_SNAPSHOT_FULL_CAPTURE`
  skips it entirely), and the restore site now calls the cache's own static (nit 8, `6bccadd08`) -
  same truth table as the removed lambda (all five parts, every layer, first stage + each stage image).
  Park, turn save and adopt are untouched - a refused retain is exactly the fresh-capture fallback
  this branch already logs (generate.cpp:11420-11421, ref/mortar-crashes.txt:63).
- Feature-OFF byte-identical (nit 6, `92b701fca`). The gated publish loop writes only
  `g_vl_slot_backed`, whose only reader is `vl_split` (generate.cpp:13490-13492) inside the beat
  registered behind the same cached-static gate `vram_report_s() > 0` (generate.cpp:13424,
  engines/qfn/include/strata/program/vram_live.hpp:22-32); `session_slot_backed` is a pure read
  (engines/qfn/src/core/session.cpp:348-352); nothing prints in the loop. With VramLive ON the code
  is identical to base. With VramLive OFF the diff only removes dead, unobservable work - stdout/
  stderr byte-identical.
- Locks / threads / stdout. The diff adds no lock acquisition, no thread and no print site, so no
  nested `g_slot_mu` (qsa_follow_trim still takes it once, layer.cpp:1892) and no new line-
  interleaving risk. nit 7 is a comment only (`07d24bd8e`), and it is truthful: no `sigaltstack`
  call exists anywhere in generate.cpp (the only hit is the comment itself, :2776).
- Generated file. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched in every
  commit of the range, and a fresh extractor run with its OUT redirected into scratch is
  byte-identical to the committed file (`diff -q` clean, 152 definitions) - no regeneration was owed.
- Tests really exercise the change (all re-run here, one module at a time, no GPU):
  `conversation_cache_test` (block at engines/qfn/src/core/conversation_cache_test.cpp:726-769,
  `enable_if` compatibility :23-38) - post-fix native `g++ -std=c++20 -I engines/qfn/include`:
  `4818 checks passed`; post-fix `-fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=0`):
  `4818 checks passed`, exit 0, no ASan/UBSan report; pre-fix (same test against
  `git show 5aeb144a6:...conversation_cache.hpp` overlaid at scratch/review-p124y2/preinc): COMPILES
  and fails at runtime - `FAIL: PLAN-p124y2: an adopted (alias) K/V is never retained as the next
  park's reuse prefix`, exit 1. The leak-note (pre-existing SAGUARO_PARK_POOL_MIB static pool,
  conversation_buffer.hpp:21-58) matches observation.
- Plan steps. Step 1 REPORT on file (`a664c4b79`), answering all four questions the plan poses (owner
  after refusal, free/move/reuse during the writer, size-vs-length pair via the single `layout()` -
  conversation_snapshot.cpp:38-82, :278, :297-298 - , and the `std::function`/vtable question).
  Step 2 committed at `b1f4b8150`. Step 3: fresh `scratch/build-p124y2f`, `CMAKE_CUDA_ARCHITECTURES=75`,
  `[180/180] Linking CXX executable saguaro-qfn`, binary mtime 2026-11-28 06:56:58 - newer than the
  last engine-source commit (06:46:35; the only later edit `c1fcabb0e` is a test-file comment); no
  GPU run. The report declines to overclaim: the crashing park was a slot park that never consults
  `reuse_` (generate.cpp:11287-11288, `reused_kv_bytes=0` at ref/mortar-crashes.txt:65), so the fix
  is defense-in-depth and the follow-pool VMM suspect stays open, made falsifiable per finding 1.
- Hygiene. Nine commits, one per step/nit, each touching only its named files; no Co-Authored-By /
  Claude-Session / Assisted-by lines in any message; worktree clean; no absolute paths in any added
  code line; no secrets in the range; scratch artifacts confined to `scratch/`; the 06:48 foreign
  comment episode (FIX-REPORT.md:98-106) is consistent with `c1fcabb0e`, whose wording matches the
  design I re-verified by the pre-fix compile above.
