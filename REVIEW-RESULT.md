# REVIEW-RESULT - L4 (1.2.6): Ling's real `pause` + the fatal-signal stack print

MERGE-WITH-NITS - `git diff d3353fec8..HEAD` (a2406aead, 8dc04ed26, 3eb7db70b, 2c7b34c92, report) read in
full against PLAN-l4-ling-pause-fatal.md and REPORT-l4-ling-pause-fatal.md; the plan's CPU modules rebuilt
and re-run on HEAD. No GPU touched here; the sm_75 build and the end-to-end pause checks go to the manager
(list last) - the REPORT's own card list stands and is endorsed. Two Low, two Nit, three Info; none blocks.

## Re-run here (CPU only, one module at a time)

- tests/ling_unit_test.cpp on the CI's exact line (.github/workflows/tests.yml:62): clean -Werror build,
  14 PASS / `ALL ling_unit_test PASSED` - matches the REPORT.
- serve/test_new_engines_ui: `Ran 41 tests ... OK`; LingPauseWords run alone: 2 OK (the words test and the
  source-contract test both really execute).
- No CUDA/HIP binary run, no engine, no nvidia-smi. The REPORT's build excuse re-verified: no nvcc on this
  box, and no maya-ling / saguaro-ling target exists in this base's CMakeLists.txt (grep empty) - it ships
  on the unmerged L0/L2 stack, so the plan's sm_75 build cannot run at d3353fec8 or here.

## What the read confirmed

- The wire is the server's wire: solo pause() writes bare `PAUSE` / `PAUSE keep` (serve/server.py:2696; the
  `PAUSE <rid>` form at :2694 goes only to multi engines and ling's READY says no multi=), and
  ling_serve_wire.hpp:24-27 accepts exactly those words and nothing else (`PAUSE 3`, `PAUSEkeep`,
  `PAUSE keep ` stay ordinary lines - queue, ERR at src/ling/ling_main.cu:1032-1033).
- The cut is real: PAUSE arms `in.stop` (ling_main.cu:635), which is exactly what the prefill stop-flag
  `&in.stop` (:1178) and its two checks (:1172, :1179) and the decode tick (:1344) already watch; both new
  flags reset per GEN (:1039-1040) the way STOP always did.
- The keep is never deeper than the read: a snapshot pushes only after a segment completed (:1179-1192),
  and the keep runs the same rule on the same inputs as the request's own reuse scan (:1229 vs :1100), so
  the stood-at depth is at most the read progress; the point is RESTORED through restore_kda_snapshot,
  which clears images_ and the mtp state (src/ling/ling_model.cu:4949-4951) - no stale image rows survive
  the cut; `live_tokens = sp.tokens` / `live_pics = sp.pics` (ling_main.cu:1236-1237) keep the next GEN's
  can_reuse_live (:1093-1096) consistent with the restored model, and disk validation guarantees every
  snapshot's picture positions sit inside its token list (ling_restore.hpp:229).
- The words do not lie in the main case: READY says keepread only where `max_snaps > 0 || !rdir.empty()`
  (ling_main.cu:968); with neither, snaps stays empty, keep_si is always -1 and a cut read takes the old
  clear/reset exactly (:1246-1250) - and the READY line is then byte-identical to base's string. (The
  mixed corner is Low 1, called as the REPORT asked.)
- OFF/unchanged paths: classify_control_line reproduces the replaced STOP/WRAP tests verbatim, ordinary
  lines still queue, a cancel with no snaps runs exactly the base branch; serve/server.py is untouched and
  its solo fallback at :1691 still sets keeps_stopped_read for a `stop pause` without keepread - the test's
  third case pins that as the server's doing; off Linux the fatal install is the empty one
  (include/maya/platform/fatal_trace.hpp:43).
- Locks, threads, stdout: no new lock anywhere - the reader thread takes ServeLines::mu only to queue an
  ordinary line (ling_main.cu:642) and control lines set atomics before it; the keep/restore path takes no
  lock at all (restore_kda_snapshot is a sequential memcpy loop, ling_model.cu:4906-4952); no nested
  acquire; the watchdog thread and its exit-3 are untouched (:877-892); every new `ling pause:` line is
  stderr and printed only after the DONE flush (:1242, :1252, :1255, :1533), so the stdout protocol never
  interleaves; the serve loop's SIGINT/SIGTERM handlers (:870-871) are disjoint from the fatal set, and
  the handler re-takes SIG_DFL and re-raises (fatal_trace.hpp:30-31), so exit-by-signal, the restart path
  and the watchdog's reading of it stand.
- The fatal handler is the siblings' exact one: same shared header, called at main's start before the
  argument loop (ling_main.cu:1559) - the pattern at src/ds4/ds4_main.cpp:4575, src/hy4/hy4_main.cpp:1929.
- Generated file: serve/qfn_engine.py untouched - `git diff --name-only d3353fec8..HEAD` names six files,
  none under engines/qfn.
- The tests exercise the change: the two unit tests hit classify_control_line and deepest_prefix_snap
  directly (the parse table, strict prefix, whole-prompt/non-match, pictures over the kept part, the tie),
  and the UI test drives the real serve/server.py start loop with a stand-in printing maya-ling's own INFO
  and READY shapes; the contract test pins the READY printf (:968), the usage line (:970), the reader's
  include and dispatch (:22, :627), both deepest_prefix_snap call sites, both `ling pause:` logs and the
  handler wiring (:21, :1559 before the argument loop).
- No secrets, no paths outside the repo (whole diff greps clean), and the five commits carry no
  Co-Authored-By / Claude-Session / Assisted-by lines.

## Findings

1. Low - the open question 1 the REPORT asked the review to call: READY says keepread whenever
   `!rdir.empty()` (ling_main.cu:968) even where `max_snaps == 0` makes every push_snap a no-op (:994), so
   a cut read stands only at points an earlier run saved (loaded at :980-987) and keeps less than "what it
   just read". Call: acceptable, not a blocker - the said word always has real standing points behind it
   (the loaded ones), the conversation is never lost, the corner needs an explicit --restore-dir under low
   free RAM, and L2's review already took the same clause. If tightened later, keep the reader-first rule:
   print READY after the disk load (:986 names the loaded count) while leaving in.start() before it
   (:972-973), and say keepread only for `max_snaps > 0 || loaded > 0`.
2. Low - the reuse tie rule changes for every GEN regardless of the pause: the replaced inline scan kept the
   OLDEST of two equally deep matching snaps (`size > best_len`); deepest_prefix_snap keeps the NEWEST
   (ling_restore.hpp:712-716, used at ling_main.cu:1100). Acceptable - it matches the L2 reviewed rule
   (8fa425b70) and is visible only where two same-length snaps both prefix-match with the kept parts'
   pictures equal; correctly flagged as a behaviour note (REPORT open question 4), not a pure refactor.
3. Nit - deepest_prefix_snap admits a zero-token snapshot (`sp.tokens.size() < best_len` admits length 0
   while best_len == 0, ling_restore.hpp:712) where the scan it replaced required `> 0`. Unreachable (the
   in-memory push needs >= 8 tokens, ling_main.cu:994; the disk load rejects nt == 0, ling_restore.hpp:533)
   and untested; adding `sp.tokens.empty() ||` to the continue makes the rule the base's word for word.
4. Nit - the pause logs read `in.pause` after the DONE flush (:1251, :1254, :1532), so a PAUSE line landing
   between the cut being noticed and the print can say the cut sentence about a request a plain STOP had
   already cancelled (the answer-side sentence needs finish == "cancel", so a clean completion can never
   gain one). stderr log only, no state effect; the same after-the-fact load pattern the in.stop checks use.
5. Info - `pause_keep` is stored and reset but read nowhere (:633, :1040): `PAUSE keep`'s prompt-aside is
   structurally the full-read-end snapshot (:1268). The REPORT's call to keep it, commented, so the wire
   carries everything it receives, is the right one.
6. Info - `PAUSE <rid>` answers `ERR unsupported command` (:1032-1033) where GLM goes silent
   (src/program/generate.cpp:1304): the solo server never sends it (serve/server.py:2694 only with multi)
   and a loud ERR on a mis-wired multi pairing is a defensible choice - keep.
7. Info - READY now prints after the snap sizing (measured :945-956, printed :968): an ms-scale reorder of
   INFO->READY, and the stdin reader still starts before the disk load (:973). Two REPORT prose pointers
   drift slightly (the usage line is :970 not :969; the full-read push is :1268 not :1265); facts right.

## Card checks left to the manager (no GPU was run here; the REPORT's list stands, endorsed)

1. The sm_75 build of maya-ling (or saguaro-ling where L0's target lands) at this HEAD - ling_main.cu is
   the only CUDA TU touched; expect the small merge overlap with the L0/L2 stack (REPORT open question 5).
2. End-to-end pause under the server: fair-slice and priority-preempt an answer (PAUSE / PAUSE keep) and
   cut a long prompt read - the `ling pause:` engine-log lines, the continuation's first PP reporting
   reuse > 0, and the resumed run producing the same tokens as an uncut run to that depth.
3. keepread truth: a STOP (not PAUSE) cut mid-read stands at its restore point too; a read cut before its
   first restore point goes back clean.
4. kill -SEGV (and -ABRT) a loaded engine: FATAL line and frames in the engine log, exit code by signal,
   the server's restart path and the watchdog exit-3 unchanged.
5. Low-RAM READY: no slots and no --restore-dir -> `stop pause` without keepread; and the mixed corner
   (finding 1) where the card allows it.
6. The HIP pass for src/ling (tools/hip_syntax_check.py) on a ROCm box.
