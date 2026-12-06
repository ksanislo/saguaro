# REVIEW-RESULT - bl15-ik2-multi-saves

VERDICT: MERGE-WITH-NITS

Diff `4cb34595265702b5f8750de9c12e2ca02c827845..HEAD` (8 commits: bl15 steps 0-5, the step-3 arity fix
ffeedd21c, the REPORT commit bb2387168) audited against PLAN-bl15-ik2-multi-saves.md and
REPORT-bl15-ik2-multi-saves.md, file by file, against the source at HEAD. No blocking finding; the
feature is correct as far as CPU-only review and tests can take it, the report is accurate on every
claim checked, and the deviations it discloses are all reasonable. Four nits and some observations
below; the manager's GPU bar stands with the list at the end.

## What the diff is

- `src/ik2/ik2_main.cu`: the gate split (step 1, :14343-14347), `slot_to_conv` (step 2, :15154-15178),
  the admit save-first (step 3, :15260-15279), the QUIT save (step 4, :15543-15589), the include (:45).
- `include/maya/program/slot_persist.hpp` (new, 34 lines): QFN's `slot_ids_continue()` /
  `slot_persist_wanted()` ported into `maya::program`, templated (Inkling 2's histories are
  `vector<int>`, QFN's `int32_t`).
- `tests/ik2_slot_persist_test.cpp` (new, 50 lines) + `CMakeLists.txt:432-436`: the rule's unit test.
- `docs/FEATURES.md:481`, `docs/INKLING2-MINI.md:171-173`, `docs/INKLING2.md:611-612` (step 5).
- `ref/REPORT-a2-parity-127.md` (step 0's source map) and `REPORT-bl15-ik2-multi-saves.md`, both
  force-added past the shared exclude (`PLAN-*.md` / `REPORT-*.md` / `REVIEW-*.md` at
  .git/info/exclude:27-28,41-42) - the house way for a task's own report (precedent the bl2 and bl16
  review commits note). The plan's "never commit REPORT/PLAN files" vs the run instruction to commit
  the report: the instruction wins, as the report's House notes say.

## Correctness (checked against the source, not just the report)

1. **The gate split is right and solo-identical.** `save_ok = !g_kv_streaming && !g_kv_q4`
   (ik2_main.cu:14344) stands over `slot_dir` (:14347); `conv_ok` (:14343) still gates `keep_n`
   (:14345) alone. At `g_par <= 1` the two are equal, so a solo start's `slot_dir` is byte-identical
   to before; the admit and QUIT blocks sit inside the `g_par > 1` scope (:15093-15593), so solo never
   reaches them. `save_ok` is used nowhere else (grepped).
2. **`slot_to_conv` (:15154-15178) reads the slot only.** `bind_slot` swaps the visits' pointers
   (:8101-8109); `full_rows` (:14525) and `snap_copy` (:14239) go through `bind_visit` on the BOUND
   slot and copy DeviceToHost; the ring's snapshots are copied out (`cv.snaps.push_back(sn)`, never
   moved), filtered to `sn.slot == s && sn.pos >= 0 && sn.pos <= n`; the end snapshot is a local `Snap`
   (:15168-15171), not a ring slot, so the ring and the slot's device state are untouched - a rollback
   after an admit save still finds its snapshot whole. `full_rows` returns int, 0 success / 1 failure
   (:14525-14578, the only `return 1` is the save=false grow path), so `if (full_rows(cv, n, true))
   return false;` (:15173) is the right polarity. The VMM staging path (`staged_out = save &&
   g_kv_vmm`, :14548) is unreachable under multi: `g_kv_vmm` is set only inside the elastic_start
   branch (:11986), and `ik2plan::elastic_start` refuses `parallel` (ik2_plan.hpp:41-43) - the plain
   DtoH path runs, as the report says.
3. **The admit save-first (:15260-15279) fires only when an overwrite is imminent.** It sits inside
   `if (L < S.hist.size() || L == r.ids.size())` (:15254), before the rollback/reset. `from_this_slot`
   is `L == S.hist.size()` (:15272): inside the branch that means the "same tokens again" logits-answer
   case or a full-conversation re-send - both reconstruct the tail from the prompt, so saving nothing
   is right (the rule's `from_this_slot` arm). For the real overwrite (L < hist.size(), the request
   diverging inside the held conversation) `from_this_slot` is false and `slot_persist_wanted` decides:
   `slot_ids_continue(r.ids, S.hist)` false (a continuation would have made L == hist.size()), so a
   diverging or truncating request saves when `slot_min` is met and no other slot holds the
   conversation. `others` (:15267-15270) points at `sh[i].hist` - `sh` is fixed-size (:15123), the
   loop is single-threaded, and only the main thread writes the histories, so no dangling or racing
   pointer. The save runs before the rollback (:15280-15293), and its end snapshot's device sync
   completes inside `snap_copy` (:14295) before the rollback's `snap_copy(snaps[best], false)` writes
   the ring back.
4. **The QUIT save (:15543-15589) is multi-scoped and the busy path is reachable.** It is after the
   `--parallel` loop ends (QUIT or input EOF) and inside the `g_par > 1` scope, before
   `g_offs.lane.reset()` / `_Exit(0)` (:15590-15592); the solo end-of-engine save (:16286-16290 area)
   is untouched. Free slots go whole (`upto = -1`, an end snapshot off the device when none marks the
   end - the state is at `hist.size()` for a finished request); busy slots go up to the largest
   snapshot position `>= slot_min` (:15561-15576), else a skip line - past such a position the slot
   holds rows no snapshot backs. The server's `close()` writes STOP then QUIT (server.py:2786-2789),
   and the engine breaks out of the loop at the `if (quit)` (:15394-15397) before the cancel-processing
   pass (:15426-15456), so the in-flight request's slot is still `busy` at the save - the busy path is
   what the server's own shutdown reaches. The 40 s budget (:15555-15558) is checked between slots;
   the watchdog cannot fire under it (it needs `SAGUARO_IK2_WATCHDOG_S`, default 600 s, of no beat
   while busy - ds4_watchdog.hpp:18-27 - and the block is bounded near 40 s plus one save).
5. **The ported rule is faithful.** `slot_persist.hpp:44-62` is QFN's
   `engines/qfn/include/strata/program/slot_persist.hpp:12-28` logic verbatim, templated; the call
   site's `cached = !S.hist.empty()` maps QFN's `sl.cached && !sl.active` (an admitted slot is never
   busy here - admit skips busy slots, :15239). The QFN admission analogue (generate.cpp:18227-18236)
   computes `from_this` from the slot's checkpoints; ik2 has none, so the whole held conversation is
   the only checkpoint and `L == S.hist.size()` is the right shape.
6. **Format interop holds.** `slot_ident` (:14355-14361) encodes model name + size + fp8/f16 +
   `M.V.size()` + KD + C + window + "v1" - neither `--parallel` nor ctx - and `M.V.size()` is the
   same under multi (the slots share the visits; bind_slot swaps pointers, it does not resize). A
   multi-saved file carries the same ident a solo writes, so `conv_read`'s ident check (:14429) lets a
   solo start read it back. The saved `Conv` matches what `park_active` builds (:14650-14654): snaps,
   `full_rows` rows, hist, sig (with the `min` guard for the shorter-than-hist sig, :15175), a fresh
   `used` off `conv_clock`.

## Feature OFF is unchanged

With `SAGUARO_IK2_SLOT_DIR` unset, `slot_dir` is "" exactly as before (:14347), `slot_on` stays false
(:14496), the startup scan/trim (:14489-14518) is skipped, and both new blocks are gated on `slot_on`
(:15271, :15548) - `slot_to_conv` is defined but never called. A solo with the folder set is likewise
unchanged (`save_ok == conv_ok` at `g_par <= 1`, and the new blocks are multi-only). The only
behaviour change is the feature itself: multi + folder now opens, scans, trims and saves.

## Locks, threads, stdout

No new locks or threads (the diff adds none; `say()` is the existing :14350-14353). The `--parallel`
loop is single-threaded over the slots (the input thread only feeds `in_q` under `in_m`, :14950-14990;
the watchdog thread reads atomics only, :8077-8099), so the `others` pointers and the ring scans race
nothing. Every new output is a whole `say()` line (stderr + one stdout `NOTE` line with fflush) - no
interleaving beyond the existing pattern.

## Generated files

`serve/qfn_engine.py` and `serve/server.py` are absent from the diff (verified). The multi READY line
(:14940-14941) is untouched, and server.py reads only ctx/stop/pause/multi=/keepread from it
(server.py:1738-1744) - nothing reads a "saves" word, so there was none to add, as the report says.
`SAGUARO_ENGINE_QUIT_S` default 50 is at server.py:2784, as cited.

## Tests - re-run here, CPU-only, one at a time

- `g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/ik2_slot_persist_test.cpp` + run:
  `ik2_slot_persist_test: ok`, rc 0 - the test covers every arm of the rule (continue, not cached,
  empty, from_this_slot, next-continues, tail-rewrite saves, other-slot-holds, nullptr others, the
  empty-next shutdown case) plus an `int32_t` instantiation.
- `cmake --build scratch/build-bl15 --target saguaro-ik2 ik2_slot_persist_test ik2_tier_test
  ik2_metal_ref_test ik2_gguf_ik2_test ik2_metal_engine_test` (nice -n 19): rc 0, clean. The six
  ik2_main.cu #177-D warnings (217/1953/3943/3951/4022/6970) are pre-existing, none on a touched line
  (checked against the report's own build log).
- `ctest --test-dir scratch/build-bl15 -R ik2`: 5/5 passed (tier, slot_persist, metal_ref, gguf,
  metal_engine), matching the report.
- `tools/check_hip_compat.py` rc 0, `tools/check_pre75.py` rc 0 (176 sources), matching the report.

The unit test exercises the ported rule; `slot_to_conv` / the admit save / the QUIT save are
GPU-side and no CPU test reaches them - the report discloses this and the manager's card batch below
is the integration proof. The plan's named modules are all accounted for.

## Nits (no blocker)

1. `CMakeLists.txt:428-431` re-indents the pre-existing `ik2_tier_test` block (2 to 3 spaces) - an
   unrelated whitespace change - while the new block at :432-436 indents 2 where its immediate
   neighbours (hy4/mm3/ik2_tier, :420-431) use 3. Cosmetic; the target builds and runs.
2. `include/maya/program/slot_persist.hpp` and `tests/ik2_slot_persist_test.cpp` lack the trailing
   newline (diff's "\ No newline at end of file"); 80 sampled `include/**/*.hpp` and `tests/*.cpp` all
   have one. The bl16-branch review noted the same for these two files.
3. Commits 3cf020958 (step 3) through 653f2155e (step 5) do not compile alone - step 3's
   `slot_to_conv(s)` passes one argument to the two-parameter lambda - and the fix (ffeedd21c) lands
   only after step 5. Disclosed in the report ("the sm_75 build's one error"); HEAD builds clean, so
   this is a within-branch bisect hazard, not a shipped one.
4. The report's step-2 citation "ik2_main.cu:15143-15196" (:50) overshoots: at HEAD the lambda is
   :15154-15178 (the comment starts at :15143; :15196 is inside `sample`). Minor citation drift.

## Observations (not defects of this diff)

1. The bl16-branch review (b26819ee1) found that `slot_to_conv` / `conv_write` can carry a snapshot's
   `last` logits into a saved file - but only once bl16 places file-snapshots carrying `last` into the
   multi ring. Under pure bl15 the multi ring never carries `last`: `prompt_done` (:15225-15229) sets
   pos/slot only and `snap_copy` (:14239-14300) writes h/KV/dr but never `last`; the keep-read path
   clears it (:15439); nothing else writes it. So the leak is bl16's to fix (clear `sn.last` in the
   multi `prompt_done`), not bl15's - noted so the merge does not attribute it here.
2. The bl16 branch's base 5e138b445 carries an independent fix of the same step-3 arity error (same
   one-line code change, slightly different comment wording). Merging the two branches will hit a
   trivial comment-level conflict at ik2_main.cu:15146-15147.
3. Report OQ 5 verified: under multi the startup scan loads folder heads into `parked` (:14512) where
   nothing consumes them - `parked` is read only by `trim_parked`/`unpark` (solo) and erased-from by
   `folder_trim` (:14482-14486), neither of which keeps anything under multi (`keep_n` 0). Harmless,
   and the plan wants the scan/trim under multi.
4. Report OQ 6 verified: `save_ok` excludes q4, and `bind_slot` does not swap the q4 `kc4/vc4`
   pointers - a pre-existing multi gap, out of this plan's scope, correctly left alone.
5. The plan's step 5 cited a SETTINGS.md `SAGUARO_IK2_SLOT_DIR` row; docs/SETTINGS.md carries no such
   row (its ik2 rows are KV/VRAM_TRACE/RECENT/..., :270-279). The coder documented where the text
   lives (INKLING2-MINI/INKLING2/FEATURES) and disclosed it (OQ 2) - the right call; adding a row
   would have been a new doc surface the plan did not actually ask for.
6. The 40 s budget is checked between slots, not inside one save; a pathological single save could
   overrun the server's 50 s. Realistic saves (DtoH of a conversation's rows + one file write) are
   sub-second, and the plan's wording ("stop saving and say so past 40 s") is met.
7. Report OQ 3 (busy-slot QUIT applies `slot_min` to the snapshot position) and OQ 4 (a busy writer's
   post-snapshot tokens are not saved) are both disclosed and consistent with the plan's "only if the
   snaps say where"; the folder's worth-saving semantics make OQ 3 the coherent choice.

## The manager's GPU bar (listed in the report, not run here - no GPU in this review)

1. `--parallel 3` + `SAGUARO_IK2_SLOT_DIR`, four 10K conversations round-robin: a file per overwrite
   (the "saved to the folder before its slot was overwritten" line), QUIT writes the rest within the
   limit, and a solo (`--parallel 1`) start reads the files back (the `slot_ident` interop proof).
2. QUIT with a request mid-flight: the busy slot saves up to its last snapshot or the skip line
   appears; the total stays under `SAGUARO_ENGINE_QUIT_S` (50).
3. `ik2_off_test`, `ik2_kernels_test`, `strata_fmt_gpu_test` on the card (unregistered in ctest on
   this tree, built by hand).
4. The hipcc compile of `saguaro-ik2` with the changed ik2_main.cu on a ROCm host
   (check_hip_compat is green here; the compile is owed).

REVIEW-RESULT.md force-added past the shared info/exclude (REVIEW-RESULT.md at :42), the house way -
the bl2 (cec1d8185) and bl16 (b26819ee1) review commits did the same. Nothing else edited or
committed; scratch/ holds this run's logs (review-build2.log, review-ctest.log, review_hip.log,
review_pre75.log, the diffs).