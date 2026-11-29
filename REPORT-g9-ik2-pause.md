# REPORT-g9-ik2-pause - Inkling 2 Mini: the PAUSE wire as GLM's, and the K / V that grows (Saguaro 1.2.5)

PLAN-g9-ik2-pause.md, base p125u-ik2-elastic-3 (the Inkling elastic chain). Two gaps from
ref/REPORT-a1-engine-parity.md section 5, both `M`: the mid-answer pause and the multi reads that never
pause (step 1, done in the engine), and the K / V "caps fixed at load" (step 2 - already grown by this
branch's own P125e / P125o / P125u chain; verified against the audit line and said exactly in section 2).
No GPU was run (none exists here) and no server was started: every check is a compile, a host-side test,
or a rule written down for Ken's cards. `serve/qfn_engine.py` appears in no commit; no hand edits of any
generated file.

## 1. What changed - step 1: the PAUSE wire as GLM's

The audit's row: "READY says `stop`, `stop multi=n` - no `pause` ... a multi read runs to its end; no
mid-answer pause". The server already gates all of that on the READY word (`can_pause`, serve/server.py:1519;
the read preemption gates at serve/server.py:5753-5756, the answer's fair slice / R122 yield at
:5803-5820): once the engine says `pause`, the fair slices cut its requests with PAUSE like GLM's. GLM's
wire (src/program/generate.cpp:1248-1321, 2328-2361, 5007-5008) is the model; `keep` means what the
server's `pause(keep=...)` docstring says (a request's first slice: the chat's next turn will not repeat
the written answer in its history).

**src/ik2/ik2_main.cu** (commit 1f8387a47):

- **READY** now says `READY <ctx> stop pause` solo and `READY <ctx> stop pause multi=<n>` with --parallel
  (ik2_main.cu:10574-10575). The legacy `@READY ctx` line (its own reader set, tools/ik2) keeps its words.
- **The wire in.** Solo: `PAUSE` / `PAUSE keep` are read by the stdin thread beside its STOP case
  (ik2_main.cu:10600-10607) - like GLM they arm a stop plus a flag (`g_pause`, `g_pause_keep`, the globals
  at :1624 next to `g_cancel`), cleared per request (:11163-11164). `--parallel`: `PAUSE <rid> [keep]` is
  handled by the loop's `take()` beside `STOP <rid>` (:10845-10862), the rid required as GLM's reader
  requires it (generate.cpp:1303-1317); a queued request it names is ended as a STOP ends it.
- **Mid-answer pause.** IK2's decode already stops at the top of its step on `g_cancel` and DONEs `cancel`
  with the conversation live at the token reached: `hist` and the device state both end at the last token
  *fed*, so a request that comes back with prompt + what it wrote feeds only its last token - GLM's
  "the snapshot moves to the last token fed" (generate.cpp:2328-2331) is this engine's standing property,
  nothing to move. The pause adds the distinction the server needs (its `pausing` bookkeeping expects
  DONE `cancel` either way) and one log line: `ik2: paused at N tokens (K written): the conversation is
  kept there` (stderr, serve_maya; :11659-11668). A speculative window that accepted past the pause line
  pushes every fed token into `hist` (ik2_main.cu:11571-11576), so the state always matches `hist`.
- **Mid-read pause - solo (the new keep).** A read that a plain STOP cancels rewinds to a kept snapshot or
  resets, as ever (results unchanged for STOP). A read a PAUSE cancels keeps what it read: the read loop
  tracks `read_pos` (the end of the last completed pass, :11313-11316, updated at :11351 and :11373 - both
  the T_sup layer-major passes and the plain ones), and the cancelled branch (:11396-11446) sets
  `hist` / `hist_sig` to `ids[0, read_pos)` and saves a snapshot there (`sn.last` empty: a prompt not
  fully read has no logits to reuse). The device state stands at read_pos exactly - that is where the
  passes left it - so the request that comes back matches `hist` up to read_pos, reads no snapshot, and
  feeds only the rest; if another conversation takes the cache meanwhile, the parked conversation carries
  the snapshot and comes back through the existing unpark path. The a4 give-back that follows keeps the
  chunks covering read_pos (kv_live() counts hist and the snapshots).
- **Mid-read pause - multi (the audit's "a multi read runs to its end" - it no longer does).** The reader
  cancel branch (:10935-10970): a PAUSE'd reader keeps its read instead of `slot_reset` - the slot's
  `hist` / `sig` take the tokens its passes read (`r.p0`), `S.last` is cleared, and a snapshot is taken at
  p0 under `bind_slot`, exactly the shape `prompt_done` leaves for a finished read, so `admit()` continues
  a resumed prompt from p0 (or restores the snapshot) instead of re-reading it. A writer ends as STOP does
  (conversation live at the token reached). A PAUSE before the first pass keeps nothing, as there is
  nothing read.
- **`keep`.** Accepted on both paths, the cut the same: this engine's read always leaves the prompt's own
  state in a snapshot at the prompt's end (:11449-11457 on every request that read), and the conversation
  machinery parks those snapshots with the conversation - the role GLM's anchored slot plays. The word
  reaches the log line (`(keep)`).
- **Unchanged where no PAUSE is sent** - byte for byte: STOP's read rewind, STOP's answer cut, every
  plain request, the ERR paths, the drafting trials, the CLI. `busy` gates the flag like STOP's.

**serve/test_priority.py** (commit 2ace9a177): `TheReadKeepDriver.test_the_pause_word_gives_the_cut_and_the_keep` -
`READY ... stop pause` (solo) and `stop pause multi=4` give `can_pause` and with it `keeps_stopped_read`
(server.py:1522, GLM's rule) - the words the engine now says; an ik2 READY without them still gets
nothing (the name-alone rule the class guards is unchanged).

**serve/test_server.py**: the `Inkling2Lines` docstring said "no PAUSE / WRAP"; the GEN line is still
those five keys only and WRAP is still never sent (`test_no_wrap_line` green) - the docstring now says
PAUSE rides beside the protocol by the READY word.

## 2. What changed - step 2: the K / V grows toward --max-context: already grown by this base, verified

The audit (dev @ a065bb515, before this branch) said "K / V caps fixed at load (ik2_main.cu:7866-7924) -
lending reclaims expert VRAM but the cache itself cannot grow past --max-context". On this base that row
is behind the code: P125e (a1+b1), P125o (a2+a3) and P125u (a4) are exactly the plan's "let the cache grow
toward --max-context as written", and the audit's cited lines are the pre-chain ones (7866-7924 is GPU
setup today; the K / V layout moved to ik2_main.cu:8648/8728). Verified line by line against the base:

- **The decision and the layout**: `ik2plan::elastic_start` (src/ik2/ik2_plan.hpp:22,41 - the ceiling does
  not fit, the committed start step does, nothing streams, one GPU, no q4 / --parallel / --tp / EP) taken
  at ik2_main.cu:8207-8222; the global visits' K / V become the *ceiling's* VMM address range with chunks
  behind the committed prefix (`g_kv_vmm`, :8220; the load commits the start step's chunks, :8728;
  `Vi.kv_cap` stays the physical commit, :8648).
- **The ceiling is what conversations run to**: `g_kv_run = ctx` - READY (:10575), `INFO ctx=`, the GEN
  guard `ids + max_new > g_kv_run` (:11111), the CLI die - so the API admits up to --max-context.
- **It grows**: `kv_grow` (ik2_main.cu:570) commits the chunks of [0, n) in position order, host-side,
  never per token - a serve request commits `ids + max_new` before its first pass and fails cleanly (NOTE
  + ERR + DONE, no kernel run) if VRAM is short (:11127-11147); a kept conversation coming back commits
  its rows (unpark / `full_rows`, a3); the drafting trials commit (:10458); the CLI commits its span at
  the load (:11697) and the window warm-up its windows (:11814). VRAM short anywhere: the old commit
  stands, the request or the trial fails, the engine runs on (a2 / a3 as REPORT-p125o said).
- **And shrinks** (a4): chunks above the live high-water are given back at a request's end (:11676), a
  cancelled or paused read's end (:11444), a kept conversation's grow-failure end (:11221) and before
  READY after the drafting trials (:10503); `KVVRAM dev=` says the chunk map at READY.
- **Fallbacks as written**: no VMM on the GPU (an old ROCm) -> a1's layout: the commit is plain-allocated
  and *announced* (READY at it), conversations run to it; streaming / q4 / two GPUs / --tp / --parallel /
  EP -> today's static layout, byte for byte. So "the cache itself cannot grow" now holds only where the
  plan's chain deliberately did not take the elastic start, and the audit's gap is closed for the resident
  one-card case it was about (the mortar's 262144 row).

No code change was needed for step 2, so there is no step-2 commit; this section is its verification.
The one audit cell still true on every layout - the kept conversations' host RAM capped by
`SAGUARO_IK2_KEEP_GB` - is the audit's `S`-column note, not this plan's sentence.

## 3. Files

- changed: `src/ik2/ik2_main.cu` (the PAUSE wire: globals :1615-1624, READY :10570-10575, stdin thread's
  PAUSE case :10600-10607, --parallel `Req::pause` :10695, `take()` PAUSE :10845-10862, the reader's
  pause-keep :10935-10970, the solo read's `read_pos` :11313-11316/11351/11373, the cancelled-read pause
  branch :11396-11446, the paused-answer note :11659-11668), `serve/test_priority.py` (the driver test),
  `serve/test_server.py` (docstring only), this report.
- scratch (not committed): `scratch/build-g9-ik2-pause/` (the sm_75 build), `scratch/g9-hip-check/pause_wire_hip.cpp`
  (the MAYA_USE_HIP stub syntax check of the new blocks).
- commits: `1f8387a47` (engine wire + docstring), `2ace9a177` (the driver test), this report.

## 4. Tests run, one at a time, and their results

- `scratch/build-g9-ik2-pause/ik2_plan_test` (the engine's unit test, from the fresh build): **ok**
  (80 checks - the commit arithmetic, the mortar fits figures, the elastic gates, the chunk arithmetic,
  the high-water and the free-chunk list; none touched this round).
- `python -m unittest serve.test_priority`: **68 ok** (67 before the new test + it; run alone, twice -
  once before and once after adding `test_the_pause_word_gives_the_cut_and_the_keep`).
- `python -m unittest serve.test_server`: **179 ok**.
- Build: `cmake -B scratch/build-g9-ik2-pause` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 13.1, the
  new dir the plan asked for) + `ninja saguaro-ik2 ik2_plan_test`: **clean** - only the three pre-existing
  nvcc warnings (`Shards::num`, `g_apu` in ik2_main.cu, `kFaRawQ4` in the kernels). The two volatile-flag
  deprecation warnings my first cut introduced are fixed (separate statements, no value of a volatile
  assignment).
- HIP: no ROCm headers on this box, as every P125 round said - the new serve-loop blocks are host-only
  (no device call is new; `ik2_vmm.hpp` is untouched), so they were extracted verbatim with stubs for
  their engine types and compiled `g++ -std=c++20 -Wall -DMAYA_USE_HIP -fsyntax-only`
  (`scratch/g9-hip-check/pause_wire_hip.cpp`): **ok**. A real ROCm compile of the engine still waits for
  the card box.
- No GPU, no server started, no weights; no test module outside the plan's three was run.

## 5. What a card test must check

1. **The words**: solo `READY <ctx> stop pause`, `--parallel` `READY <ctx> stop pause multi=N`; the
   server's can_pause / keeps_stopped_read follow (dashboard: a LOW request now pauses instead of losing
   its read). On a P125 elastic card READY still carries the `NOTE context:` line and `KVVRAM`.
2. **Mid-answer pause, results unchanged**: one request with `SAGUARO_FAIR_SLICE_S=1` (or a LOW priority
   + a waiting NORMAL), temperature=0, seed fixed. Expect the server line `fair slice: ... this one
   continues after it` / `priority: a low answer paused at N tokens ...`, the engine log
   `ik2: paused at N tokens (K written): the conversation is kept there`, the resumed call's DONE reusing
   prompt + written tokens (`cached`, and PP showing the one-token read), and the final answer **identical
   to the same request run unpause** (same seed; the slices' segment figures sum to the request's own).
3. **Solo read pause**: a long prompt (> a few chunks) at a LOW priority with a NORMAL waiting - the
   engine log says `ik2: paused in the read at X of Y prompt tokens`, the resumed call reuses **X** (not
   0, not just the last-message snapshot), its answer is byte-identical to the unpause run, and the whole
   server log keeps the promise line: `the low prompt read continued` with the reused figure.
4. **Multi reads pause** (the audit's gap): `--parallel 2+`, one LOW request reading a long prompt while
   a NORMAL waits: engine log `ik2: paused rid R in the read at X of Y ...`, the request's return reuses
   X (`PP ... reused`), the other conversation keeps decoding, and a plain cancel of a read *still drops*
   it (slot_reset - check a client-disconnect mid-read and re-send: full re-read, right answer).
5. **Growth under the pause** (steps 1+2 meet): on a P125 elastic card, walk a past-the-commit read chunk
   by chunk *with pauses between* - `KVVRAM` committed never below the paused read's position, a session
   end gives the grown chunks back (the `kv:` NOTE lines), the P124t 2 % rule (mem_vs_ctx) holds at 32768
   vs 262144, and the drafter stays left in / out exactly as the P125u card row established.
6. **No-pause paths are the old ones**: no fair slices (`SAGUARO_FAIR_SLICE_S=0`, no waiters) -> byte-for-
   byte today's answers; STOP mid-read rewinds as before; STOP mid-answer keeps the conversation as before;
   the legacy `@READY ctx` tools (tools/ik2/*.sh) see unchanged words.

## 6. Open questions

1. **The legacy `@` protocol**: `@READY ctx` gained no `pause` word (its readers are scripts outside this
   tree, and nothing sends PAUSE there). Should it say its capabilities too, or is the maya protocol the
   only one that grows? (P125e open Q 8 flagged the same line set for the ctx figure.)
2. **How deep `keep` goes**: GLM anchors the paused prompt's state in a slot so nothing may supersede it;
   here it is the end-of-prompt snapshot, which lives in the n_snaps ring (8) and in the parked
   conversation. A paused answer whose conversation is then parked *and* the folder budget trims it could
   leave the no-reasoning follow-up re-reading from the last-message snapshot or 0. Worth protecting the
   paused prompt's snapshot (an anchor flag on Snap) - or measure on the card box first?
3. **Solo fair-read timer**: `SAGUARO_FAIR_READ_S` pauses reads on multi engines only (server.py:5701);
   solo reads pause via the R122 step_aside path only. As GLM's wire - kept. Say the word if solo wants
   the timer too now that can_pause answers for it.
4. **Drafting across a slice**: a paused answer resumes as a fresh GEN - its prompt-lookup restarts from
   the resumed prompt and a past-the-commit slice still runs undrafted (a3's rows), so per-slice draft
   acceptance stats restart (the server sums the segments' figures). Exact answers, different drafts -
   acceptable, or should the lookup carry across (lk is `static`)?
5. **Multi + growth**: --parallel is never taken on an elastic start (ik2_plan.hpp's gate), so a paused
   multi read keeps rows of a cache that still cannot grow - consistent with P125e's gate, listed so the
   audit's row can be re-marked without surprise.
6. **HIP**: the new wire is host code and stub-checked, but the engine has not compiled under a real ROCm
   since this change; the card box's HIP build is the proof.
