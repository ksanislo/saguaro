# REVIEW-RESULT - port-maya-960, cycle 2 (git diff ec20e9978..HEAD vs PLAN/REPORT/FIX-REPORT-port-maya-960)

**Verdict: MERGE-WITH-NITS.** Cycle 1 was FIX-FIRST on the card script alone (engine + docs merge-ready then,
re-verified here unchanged). The three fixed findings are fixed and verified end to end this cycle - the
SPEED parser now reads lines the engine log really holds, in the engine's real formats, and the off-card ab
re-run reproduces the report's numbers exactly - and one NIT is all that remains (a stale line citation in
the report; substance correct). The engine + docs commits (c15444bfa, f77231ec7) stand as cycle 1 found
them: faithful to upstream, default-OFF bit-identical by construction, locks/threads clean, gates pass.
The card script (bb3baf5ac + fix 674e59d06) is ready for the manager's card window.

## Cycle 1 findings - disposition verified

1. **(HIGH, fixed at 674e59d06) the SPEED parser read the DONE lines from the engine log; the DONE lines
   never get there.** Verified fixed, at the source and end to end:
   - the wiring the fix claims is real: the engine prints its DONE lines to **stdout** (generate.cpp:2843
     single-conversation, :3424 multi), serve.server runs the engine with `stdout=subprocess.PIPE`
     (consumed in-process at serve/server.py:1797) and `stderr=self.log` (serve/server.py:1771-1772), and
     the only stdout mirror into the log is `_ik2_log` (serve/server.py:1939), saguaro-ik2's alone - so the
     engine log holds only the engine's stderr lines.
   - the new parser (scratch/port-maya-960/run.sh:244-266) reads exactly the engine's per-request stderr
     lines: `glm stat: decode %.2f ms/tok (%.2f tok/s) | ...` (single conversation, generate.cpp:2854, the
     only "glm stat:" emitter in the tree) or `glm multi: request %d done (%s): %lld tokens in %.1f s
     (%.1f tok/s), %zu running` (SAGUARO_GLM_SEQS>1, generate.cpp:3447) - both formats re-read from source
     this cycle; the tok/s is taken from the line, nothing recomputed.
   - decoys cannot match: the gap line (generate.cpp:4206, "... (%.1f tok/s there)") has no `done (`; the
     mtp lines (:3430, :2924, :2927, "glm multi mtp:") are not "glm multi: request"; the other "glm multi:"
     lines (:3135, :3827, :3995, :4050, :4062, :4097, :4101, :4125, :4185, :4721) none carry `done (`; the
     finish strings inside `done (...)` are "length"/"stop"/"cancel" (generate.cpp:2644/2754/2648 et al.),
     paren-free, so `[^)]*` is safe. I extracted the parser verbatim from the committed run.sh and ran it
     over synthetic logs in the exact engine formats with every decoy: single -> 133.33 / 138.89 (the
     warm-up's 125.00 skipped), multi -> 128.00 / 116.40, a DONE-only log -> nothing. Matches the coder's
     fixcheck numbers.
   - no startup pollution: the SAGUARO_GLM_WARM_PROMPT warm-up (generate.cpp:5223-5246, default off) calls
     `model.prefill` directly - no request, no stat line - so the first stat line in a fresh log is the
     script's own warm-up request and the `toks[1:3]` skip (run.sh:264) lands on q1/q2.
   - the log-truncation addition (run.sh:227, `: > "$ELOG"`) is needed and works: serve.server APPENDS
     (serve/server.py:1765); a re-run over the same OUT still left exactly three stat lines per engine log.
   - end to end, my own fresh off-card runs (CPU-only, the engine is scratch/port-maya-960/test/fake_server.py
     via the pywrap PYTHON knob, nice -n 19, one at a time): identical arms REPEATS=2 exit 0,
     "decode tok/s: q1 125.00  q2 125.00" on every arm/rep, every engine log three stat + three tier-diag
     lines and no DONE; differing arms exit 0 with "DIFFERS - first difference at character 38 of 45" /
     "37 of 44" - the report's exact figures; an arm's reps disagreeing exit 2 FAIL determinism.
2. **(HIGH, fixed at 674e59d06) the rid-first DONE regex only matched the multi shape.** Verified gone: no
   DONE regex remains in run.sh (the four "DONE" mentions left are comments, run.sh:37/209/248/395). The
   premise re-confirmed too: the default single-conversation DONE (generate.cpp:2843) is rid-less with
   %.1f ms fields, which the old `(\d+)` could not match.
3. **(MEDIUM, fixed at 457d34254) the report overstated the card-script verification.** Verified fixed:
   item 6 no longer attributes the number to the DONE parser, and the CORRECTION paragraph
   (REPORT-port-maya-960.md:139-159) records the finding, the proof, the fix and the re-run results - every
   claim in it re-verified above, including the harness re-wire (fake_server.py now writes only the real
     engine-log wire - the per-request `glm stat:` line plus the tier-diag lines under TIER_DIAG, no DONE
   anywhere; read this cycle, and my ab runs confirm the logs). The harness stays untracked under scratch/
   (git ls-files scratch/: run.sh alone) - the house pattern, as the report says.
4. **(LOW, unchanged by design) `admit_evict` is write-only** (glm_fast_path.cu:6142, field
   glm_fast_state.hpp:840, read nowhere). FIX-REPORT's disposition stands: upstream ships the same
   write-only counter, the port is faithful, and the TIER EVIDENCE columns move without it. Noted for the
   manager only, as cycle 1 framed it.
5. **(INFO, no action) the stale device RAM-table window** between the ADMIT eviction's host-side
   `ram_of` clear (glm_fast_path.cu:6139) and the boundary's (0) step (:7005-7008). Inherent to upstream's
   design; the `pt == 0` gate (:6128) keeps provisional routes out; disclosed (report open question 4).

## New findings

### NIT

- **N1. The report's env-read citations are stale.** REPORT-port-maya-960.md:53-54 says the two new docs
  rows reference `SAGUARO_GLM_RAM_EVICT` / `_RAM_FREE` / `_ROUTE_AFFINITY` / `_CPU_LANE`, "all read by this
  tree's engine (glm_fast_path.cu:6982/:7224, glm_fast.cu:6762)". The reads exist - verified - but at
  different lines: RAM_EVICT at src/core/glm_fast_path.cu:7015, RAM_FREE at :7267, ROUTE_AFFINITY at
  src/kernels/cuda/glm_fast.cu:6762 (the cited line is right, the file's directory is dropped), CPU_LANE at
  glm_fast_path.cu:4026-4028 (uncited). The two glm_fast_path.cu numbers look like the pre-port positions
  (the port's own insertions shift them +34/+44). Substance correct - every referenced setting is read by
  the engine - so this is a citation nit, no action owed beyond the next touch.

## Verified - no findings

- **Fidelity (re-run this cycle)**: check_fidelity.py ALL OK; the scratch upstream copies are byte-identical
  to the PR head's blobs (cmp against `git show 34e45f68b:src/core/glm_fast_path.cu` / `...glm_fast_state.hpp`);
  the two docs rows are byte-identical to upstream's added lines (c8c934cca + 34e45f68b) after the
  MAYA_GLM_ -> SAGUARO_GLM_ rename (I diffed them myself), and they sit immediately after
  SAGUARO_GLM_VRAM_EVICT (docs/SETTINGS.md:150-152). The one deviation is the disclosed `pt == 0` gate
  (glm_fast_path.cu:6124-6128 + its comment), consistent with the free-slot scan beside it (:6111); upstream's
  file had no provisional routes.
- **Feature OFF = bit-identical by construction (re-verified)**: `demote_all` false reduces the condition at
  glm_fast_path.cu:7231 to the old expression verbatim; `admit_all` false skips :6128-6144 entirely; the (0)
  loop (:7006-7008) iterates the empty `admit_cleared` (glm_fast_state.hpp:839-840). No kernel, no launch,
  no arithmetic - host-side tier bookkeeping only; no new prints anywhere in the engine diff (grep). The
  card script's OFF arm carries neither switch (base by construction; verified in the written test configs).
- **Locks (re-verified)**: both new sites run under locks the surrounding code already holds - the service
  thread's route-loop `lock_guard` (glm_fast_path.cu:5966) covers the ADMIT block (:6128-6144); the
  boundary's `lock_guard` (:6900, after it waits for `processed == expected`) covers the (0) step
  (:7005-7008). No nested acquire of a non-reentrant lock, no new lock type. `admit_cleared` is pushed only
  by the service thread and drained + cleared by the boundary, both under that mutex; the boundary's wait
  guarantees every push of the token precedes the drain. The ADMIT scan takes only `kRHold` slots
  (:6131) and only experts of layers the token passed (`ok2 / g.n_expert < il`, :6133).
- **Threads / stdout**: no new prints in the engine diff -> no stdout interleaving risk; run.sh's progress
  echo goes to stderr (run.sh:231) so the captured tok/s lines are the parser's alone (re-confirmed by the
  clean ab output).
- **Generated-file rule**: serve/ and engines/ are outside the diff (`git diff ec20e9978..HEAD -- serve/
  engines/`: empty); serve/qfn_engine.py untouched, the rule engaged nowhere. VERSION stays 1.3.5-dev,
  CHANGELOG.md untouched (diff empty).
- **Applicability gate (re-verified)**: survey item #960 (scratch/REPORT-up-maya-1207.md:75) is a direct
  carry - not 'evaluate', not conditional - "Exact? yes (same bits)", effort S-M, risk low-med, fit naming
  4x T4 / 9070 XT; the base tree has no GLM_DEMOTE/GLM_ADMIT in src/, include/, tools/, tests/
  (`git grep` at ec20e9978: no hits). Porting was correct.
- **Commits / hygiene**: seven named-path commits (c15444bfa engine, f77231ec7 docs, bb3baf5ac card script,
  ff0e6c4fa REPORT, 674e59d06 the parser fix, 457d34254 the report correction, e16c4fd19 FIX-REPORT), each
  commit's --stat exactly its named files; single author; no Co-Authored-By / Claude-Session / Assisted-by
  lines (grep over the range: none); run.sh mode 644; the tree is clean.
- **Boundaries**: no paths outside the repo in the diff except the sanctioned Python knob
  (/opt/llm/saguaro/.venv/bin/python, run.sh:80, with a python3 fallback) and a prose mention of the
  plan's off-limits /data/llm paths in the report (REPORT-port-maya-960.md:177, not a used path). No
  secrets: the only "api_key" hits are the script dropping it from the test config (run.sh:124) and the
  prose saying so.
- **Tests re-run by this review** (CPU-only, one at a time, nice -n 19; no nvcc/hipcc on this box):
  check_fidelity.py ALL OK; the real src/core/glm_fast_state.hpp `-fsyntax-only -std=c++20 -Wall -Wextra`
  rc 0 zero warnings (g++ 14.2, the report's compiler; stub cuda_runtime.h/ggml.h); the four regions
  verbatim through the regenerated mini TU (gen_regions_tu.py) rc 0 zero warnings;
  tools/saguaro/rename_upstream.py --check CHECK OK; tools/test_settings_doc.py 5 OK; run.sh `bash -n`
  clean and MODE=dry prints every command and writes nothing; the parser extracted verbatim over the
  exact-format synthetic logs (above); the off-card ab re-run on the fixed script + fixed fake - identical /
  differing / nondet (exit 2) / TIER_DIAG=0 placeholders / identical-tier WARN / warn_inert's warnings +
  CPU_LANE=0 note / ENVS reaching both arms' configs / log truncation on re-run - all as claimed.
- **Test coverage of the change**: unchanged from cycle 1 - no test target exercises the changed tier logic
  (the PR ships none; the tree's host tests cover glm_memory.hpp / glm_slot_writer.hpp, not FastState's
  tier paths). The report states this accurately; the stub compiles + the fidelity proof + the card script's
  off-card harness are what exist off-card, and the real proof is the manager's T4 ab.
- **Host classes** (the plan's 12-07 rule): T4 sm_75 APPLIES (the served class - GLM's only SPEEDS.md row,
  the survey's fit); RX 9070 XT gfx1201 build only (GLM not served there); P40 sm_61 build only (CUDA 12.x;
  CUDA 13 refuses sm_61); Mac Metal NOT APPLICABLE - re-verified: the maya_metal library compiles
  src/metal/* only (cmake/metal_backend.cmake:107-108), glm_fast_path.cu lives in maya_engine
  (CMakeLists.txt:862).
- **License**: NOTICE.md:3-8's Project Maya + Strata credit covers the port (re-read); no NOTICE change
  owed, per the fe7a30174 / 92af4d4d3 / port-maya-1045 precedent.

## GPU tests left to the manager (none run here - no toolkit on this box, cards untouched)

Per class, the card script is scratch/port-maya-960/run.sh (committed; mode 644):

- **T4 sm_75 (4x) - APPLIES**: `MODE=build BUILD_KIND=cuda BUILD_ARCH=75` (the real sm_75 compile is owed -
  the stub syntax checks are not the compile), then `MODE=ab BIN=<this branch's maya>
  CFG=<a config that actually spills>` - identical tier lines = not spilling (WARN) - with
  `ENVS="SAGUARO_GLM_RAM_EVICT=lru"` to reproduce upstream's measured triple; grade EXACTNESS / SPEED /
  TIER EVIDENCE into plans/q1/PORT-RESULTS.md. A `?` SPEED cell means the arm's engine log holds no stat
  line for that request (fast path off or nothing produced - generate.cpp:2852's gate): do not grade that
  arm's speed, check the log first.
- **RX 9070 XT gfx1201 - build only**: `MODE=build BUILD_KIND=hip BUILD_ARCH=gfx1201`.
- **P40 sm_61 - build only**: `MODE=build BUILD_KIND=cuda BUILD_ARCH=61` (a CUDA 12.x toolkit).
- **Mac Metal - not applicable** (verified above).
- The real nvcc/hipcc build of saguaro-glm on any class with a toolkit.

Review evidence (the parser extraction, the synthetic logs, the ab re-run outputs, the cycle-1 copy) stays
under scratch/review-port-maya-960/cycle2/; nothing outside the worktree was read, listed or written; no
GPU, no engine run, no nvidia-smi touched; no sub-agents.