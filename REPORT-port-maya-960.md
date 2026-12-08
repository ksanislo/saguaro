# REPORT-port-maya-960

The carry-over GLM item #960 (top-10 item 5 of REPORT-up-maya-1207, itself recovered from this repo's
git history at f39bb5dcd into scratch/REPORT-up-maya-1207.md - the plan's /data/llm paths are off-limits
under the run brief): upstream PR #960's two commits - `c8c934cca` "GLM: MAYA_GLM_DEMOTE=all - an expert
evicted from VRAM always moves into the RAM tier" and `34e45f68b` "GLM: MAYA_GLM_ADMIT=all - a decode's
disk read with no free RAM slot takes the least recently used RAM expert's slot of a passed layer"
(author mrsirg97-rgb; the PR is OPEN upstream - `git grep GLM_DEMOTE origin/main` is empty, so the port
source is the PR's own commits at refs/remotes/origin/pr/960, already in this repo's object store; no
network operation). Branch saguaro/q1-port-maya-960, base saguaro/dev ec20e9978, three named-path commits:
c15444bfa the engine, f77231ec7 the docs, bb3baf5ac the manager's card script. Target 1.3.6 (VERSION stays
1.3.5-dev; the release process owns it, the 8233a8018 / port-maya-1045 precedent).

## Applicability gate (the plan's "evaluate or conditional - answer first" clause)

#960 is neither marked 'evaluate' nor conditional in the survey (unlike #1045's Q3): it is a direct
"carry" - "every expert the tiers already paid for is kept, so a spilled GLM-5.3 reads less from the SSD:
decode +21%, the same bits", graded "Exact? yes (same bits)", effort S-M, risk low-med, and the report's
own check ("unported - no GLM_DEMOTE in our tree") verifies here: `git grep GLM_DEMOTE` / `GLM_ADMIT` over
src/, include/, tools/, tests/ is empty at the base. The fit column names "GLM spilled decode on 4x T4 /
9070 XT" - our fleet. It applies; ported.

## What changed

**src/core/glm_fast_path.cu** (+45/-1, three sites, all in the GLM fast path's host-side tier logic):
- the DEMOTE switch: `static const bool demote_all` reading `SAGUARO_GLM_DEMOTE` (=all), placed where
  upstream placed it (after `ram_victim`, before `tier_gc` in `fast_boundary`), and the spare-refill
  demotion's condition widened to `R.st[rs] == kRFree || demote_all || rc_min < bc` - a VRAM victim always
  drops into the RAM tier (its victim there by the RAM policy) instead of only when its aged count beats
  the RAM tier's least-used; otherwise it is dropped and read from the disk again.
- the ADMIT switch: `static const bool admit_all` reading `SAGUARO_GLM_ADMIT` (=all), inside
  `fast_service`'s miss loop right after the free-RAM-slot scan: a disk read with no free slot takes the
  least recently used HELD expert's slot of a layer the token has already passed (`ok2 / g.n_expert < il`,
  lowest `R.tick`), the evicted expert's `ram_of` entry dropped, `left[]` stamped 2 (evicted from RAM),
  the key queued in `admit_cleared`, `admit_evict` counted - instead of landing in staging and being
  dropped after its route.
- the boundary's new "(0)" step (in `fast_boundary`, right after the `upd` lambda - which
  `glm_prefill.cu`'s boundary call shares): the experts ADMIT evicted during the token go out of the RAM
  table (`upd(F->rtab_key(k), 0ull)`) unless read back since (`ram_of[k] >= 0`), then the queue clears.
  Both new sites run under the same `F->mu` the surrounding code holds (the service thread's push and the
  boundary's drain), as upstream's do.

**src/core/glm_fast_state.hpp** (+5): `FastState` gains `std::vector<int> admit_cleared` and
`uint64_t admit_evict` beside the tier diag counters, with upstream's comment under our spelling.

**docs/SETTINGS.md** (+2): the two rows after `SAGUARO_GLM_VRAM_EVICT` - upstream's added lines with the
house names (`SAGUARO_GLM_DEMOTE` / `SAGUARO_GLM_ADMIT`, off; the `=all` semantics, the pairing with
`SAGUARO_GLM_RAM_EVICT=lru`, upstream's measured figures - 16.1 -> 18.7 -> 19.2 tok/s and disk
0.305 -> 0.236 / 0.225 GB a token on 2x RTX 5090 with 8 GB pools + a 50 GB RAM tier; the triple
9.7 -> 11.7 tok/s and disk 55.4 -> 39.7 reads a token on Maya-XS with a 60 GB RAM tier; "the answers are
the same as without it except for which experts the CPU lane computes"; ADMIT: "only where experts sit
changes: with SAGUARO_GLM_CPU_LANE=0 the answers are bit for bit the same"). The rows reference
`SAGUARO_GLM_RAM_EVICT` / `_RAM_FREE` / `_ROUTE_AFFINITY` / `_CPU_LANE`, all read by this tree's engine
(glm_fast_path.cu:6982/:7224, glm_fast.cu:6762).

**scratch/port-maya-960/run.sh** (committed with -f past the gitignored scratch/, mode 644 like its
siblings): the manager's card script, three modes (ab / build / dry) - detailed in the card-script section.

## The switch decision (the plan's rule)

Both switches default OFF, exactly as upstream ships them. The plan's rule - "default OFF if numerics
change, else ON only if bit-identical" - points to OFF anyway: upstream's own texts say the answers are
the same "except for which experts the CPU lane computes" (DEMOTE) and bit-identical only "with
MAYA_GLM_CPU_LANE=0" (ADMIT) - i.e. with the CPU lane on, which experts sit where can move the last bits
(CPU-lane vs GPU computation of the same expert is not pinned bit-identical in this tree). The survey's
"Exact? yes (same bits)" is the residency claim, and the card script's A/B is what proves it per class.
The default-OFF path is bit-identical BY CONSTRUCTION, not by measurement: `demote_all` false reduces the
DEMOTE condition to the old expression verbatim; `admit_all` false skips the ADMIT block entirely; the
(0) loop iterates the empty `admit_cleared`. No kernel, no launch, no arithmetic changes - the port is
host-side tier bookkeeping only.

## License

Main-tree code (`src/`, `docs/`) - MIT, portable with NOTICE credit (REPORT-up-maya-1207 section 2); the
credit at NOTICE.md:3-8 (Project Maya + Strata, their MIT licenses kept in LICENSE) covers it, so no
NOTICE change is owed - the fe7a30174 / 92af4d4d3 / port-maya-1045 precedent. The PR is an external
author's (mrsirg97-rgb), unmerged: ported under the house procedure the report names (merge, resolve,
`tools/saguaro/rename_upstream.py`, cite "(upstream <hash>, ported)") - done: the commits cite
"(upstream c8c934cca + 34e45f68b, ported)", the rename layer ran (below), no attribution lines anywhere.
Nothing under the Project Maya Attribution License is touched (the qwen4moe engine is not involved).

## Fidelity and the one disclosed adaptation

`scratch/port-maya-960/check_fidelity.py` diffs every ported region against upstream's post-change text
(origin/pr/960) after the house rename: the DEMOTE lambda, the DEMOTE condition, the ADMIT block (minus
the disclosed adaptation), the boundary (0) block and the state fields are byte-identical; no leftover
MAYA_/STRATA_ name in either file. The rename layer also settles upstream's own split spelling: the
DEMOTE code read `STRATA_GLM_DEMOTE` while its docs row said `MAYA_GLM_DEMOTE` (and the ADMIT code read
`MAYA_GLM_ADMIT`) - the house pattern maps all of them to `SAGUARO_GLM_DEMOTE` / `SAGUARO_GLM_ADMIT`, so
the port carries one name per switch, code and docs alike.

The ONE deviation, disclosed in the code comment itself: this tree has provisional routes (`pt`: a
pipelined window's token past its first, gf::ProvLog - its bookkeeping waits for the window's keep) that
upstream's glm_fast_path.cu lacked, so the ADMIT block is gated `pt == 0` like the free-slot scan beside
it already is ("a provisional route reads into staging: a RAM slot it filled would outlive a cancelled
token" - an expert a provisional route evicted would be gone for a token that may never commit). Upstream's
block had no such gate because its file had no provisional routes. Everything else in the block is
upstream's, hunk for hunk.

## Tests run and their results (all CPU-only; no nvcc/hipcc on this box - `command -v nvcc hipcc` empty)

Run one at a time, in a fresh scratch dir, under nice -n 19 where compiled:

1. `scratch/port-maya-960/check_fidelity.py` - ALL OK (the five regions byte-identical after the rename;
   the ADMIT gate's `pt == 0` term and its three comment lines the disclosed deviation).
2. The real `src/core/glm_fast_state.hpp` compiled host-side (`-fsyntax-only -std=c++20 -Wall -Wextra`,
   g++ 14.2, stub `cuda_runtime.h` / `ggml.h` under scratch/port-maya-960/stub/ - the real ggml.h comes
   from setup.py's llama.cpp fetch): rc 0, zero warnings - the FastState fields check against the real
   header chain (glm_model.hpp, granule_arena, remote_experts, glm_fast.hpp, glm_kv_stream, ...).
3. The four ported regions verbatim against the real declarations through a generated mini TU
   (`gen_regions_tu.py` extracts them by line range from the committed file; same stubs and flags):
   rc 0, zero warnings. (The full glm_fast_path.cu compile needs the CUDA toolkit - the manager's.)
4. `tools/saguaro/rename_upstream.py --check` tree-wide: CHECK OK, rc 0 (no renameable name left; the
   listed hits are the tool's own exception list - CMake option words like MAYA_USE_HIP).
5. `tools/test_settings_doc.py`: 5 OK (the two new rows are on the page; every serve//saguaro.py-read
   SAGUARO_* setting still documented; the ENGINE_CHECKED list untouched - the new switches are engine
   development switches like their RAM_EVICT/RAM_FREE neighbours, documented on the page anyway).
6. The card script off-card (never a card run here): `bash -n` clean; `MODE=dry` prints the ab/build
   commands and writes nothing; the error paths fail with their messages (no MODE, unknown MODE, the
   production port 5812, missing BIN/CFG, a missing config file, REPEATS=abc, OUT=. ); and the ab verdict's
   branches exercised end to end against a fake serve.server + engine (scratch/port-maya-960/test/
   fake_server.py via a PYTHON wrapper: /health, /v1/models, /v1/chat/completions, the log lines the fake
   wrote - see the correction below):
   - identical arms: exit 0, "EXACTNESS: bit-identical", the per-arm decode tok/s (125.00 on the synthetic
     lines), the arms' differing tier-diag lines, no WARN;
   - differing arms: exit 0, "DIFFERS - first difference at character 38/37 of 45/44" + snippets + the
     CPU-lane caveat + the no-GLM-KL-tool note (a cross-arm difference is the measurement, not a failure);
   - an arm's own reps disagreeing: exit 2, the four files named, "FAIL determinism";
   - TIER_DIAG=0: the "<no tier-diag line>" placeholders, no diag env in the generated configs;
   - identical tier lines: the not-spilling WARN;
   - warn_inert on a warning config: COMPLETE_POOL / DISK_SKIP_W warnings + the CPU_LANE=0 note;
   - ENVS reaches BOTH arms' configs (RAM_EVICT=lru; the off arm carries no new switch);
   - write_test_config verified: exe/log/slot-dir rewritten under OUT, api_key dropped, the card's args
     kept, the arm's switches in the env.
   Two script bugs found and fixed during this testing: the determinism check first compared the OFF arm
   against the ON arm's hash (conflating determinism with exactness - now per-arm), and run_arm's progress
   echo polluted the captured stdout (now stderr).

   CORRECTION (REVIEW-RESULT.md findings 1-3, fixed on this branch at 674e59d06): the item above
   overstated what the off-card test proved about the SPEED parser.  The fake replaced serve.server AND
   the engine in one process and appended the engine's serve DONE lines to the test config's log itself -
   a wire the real engine does not have: the real engine prints its request lines (PP/T/DONE) to stdout
   (generate.cpp:2843 single-conversation, :3424 multi) and serve.server runs it with stdout=PIPE
   (consumed in-process) and stderr=log (serve/server.py:1771-1772), so the engine log only ever holds
   the engine's stderr lines.  The review proved this empirically against the real serve/server.py wiring
   (scratch/review-port-maya-960/test_done_location.py + fake_glm_engine.py: after a full StrataEngine
   request the log holds the "glm stat:"/"glm tier diag" stderr lines and no DONE).  The test therefore
   verified the verdict branches but not the wire, and could not catch the parser reading DONE lines out
   of the log - on a real card every arm would have printed "decode tok/s: q1 ?  q2 ?" and the verdict's
   SPEED row, the plan's 12-07 rule's grading input, would have pointed at numbers never produced.
   Fixed: the parser now reads the engine's real per-request stderr lines - "glm stat: decode X ms/tok
   (Y tok/s)" (single conversation, the default, generate.cpp:2854) or "glm multi: request N done (...):
   ... (Z tok/s)" (SAGUARO_GLM_SEQS>1, generate.cpp:3447), one per request in arrival order, the same
   warm-up skip - and the rid-first DONE regex (which only ever matched the multi shape) is gone.
   fake_server.py now writes the real stderr wire to the log (no DONE anywhere), and the off-card ab was
   re-run end to end on the fixed script: identical arms REPEATS=2 exit 0 with "decode tok/s: q1 125.00
   q2 125.00" on every arm/rep and every engine log holding three stat + three tier-diag lines and no
   DONE; differing arms exit 0 with DIFFERS at character 38/37.  The harness fix stays untracked under
   scratch/ (the house pattern: the scratch evidence is untracked, run.sh alone committed).

Not run: no engine build (no toolkit), no ctest (the PR ships no test target and the tree has no
host-only test for this tier logic - the only host test beside glm_fast_state.hpp is glm_slot_writer_test,
which covers the different glm_slot_writer.hpp header, untouched), no
GPU anything, no engine run, no nvidia-smi. serve/qfn_engine.py untouched (no engines/qfn change; the
generated-file rule is engaged nowhere); engines/, serve/, saguaro.py, VERSION, CHANGELOG.md all outside
the diff (`git diff ec20e9978..HEAD --stat` over them: empty).

## GPU tests left to the manager (the plan's 12-07 per-host-class rule)

The card script is scratch/port-maya-960/run.sh (committed; mode 644). Per class:

- **T4 sm_75 (4x) - APPLIES, the served class**: GLM-5.3-Flash's only SPEEDS.md row (17.3/364, Maya-L
  IQ3_S) and the survey's fit for #960 names 4x T4. `MODE=ab BIN=<this branch's saguaro-glm>
  CFG=<the card's spilled GLM config>` - the config must actually spill (a pack larger than VRAM + the
  RAM tier; the script's tier-diag lines show whether the switches fired - identical lines = not
   spilling, WARN). Prints per the rule: EXACTNESS (bit-identical, or the differing positions - grade the
   CPU-lane caveat), SPEED on vs off (the engine log's per-request stat lines' tok/s - the engine's
   stderr, the DONE lines go to its stdout; upstream 16.1 -> 18.7 -> 19.2 with
   RAM_EVICT=lru, the triple 9.7 -> 11.7), and the tier evidence (drops -> demotions). `ENVS="SAGUARO_GLM_RAM_EVICT=lru"`
  reproduces upstream's measured triple. build: `MODE=build BUILD_KIND=cuda BUILD_ARCH=75` (a NEW dir
  under nice -n 19; the real sm_75 compile is owed - no toolkit here).
- **RX 9070 XT gfx1201 - build only**: GLM is not served there (SPEEDS.md's GLM column empty), so no
  exactness/speed is owed; `MODE=build BUILD_KIND=hip BUILD_ARCH=gfx1201` proves the ported host-side
  tier code compiles under ROCm's clang (the same .cu sources; tools/check_hip_compat.py rc 0). The
  survey's 9070 XT mention is a spill-decode class: if a spilled GLM config is run there, ab applies as
  always.
- **P40 sm_61 - build only**: GLM runs on a P40 with its own kernels (MODELS.md #212) but has no served
  row; the port is host-side C++ - no sm_70+ intrinsic, no CUDA-only name (tools/check_pre75.py).
  `MODE=build BUILD_KIND=cuda BUILD_ARCH=61` (a CUDA 12.x toolkit; CUDA 13 refuses sm_61). No card row
  owed; run the ab there only if a P40 GLM config exists and the manager wants the row.
- **Mac Metal - NOT APPLICABLE**: the Metal engine is src/metal/glm_metal* (its own expert handling);
  glm_fast_path.cu is not in the Metal build. Nothing to grade.

Plus, on any class with a toolkit: the real nvcc/hipcc build of saguaro-glm (the syntax checks above are
the stub-substitute, not the compile) and the ab's exactness/speed rows for the grade into
plans/q1/PORT-RESULTS.md.

## Open questions

1. #960 is an OPEN PR upstream (head 34e45f68b, created 11-05, updated 11-11): if it merges changed, the
   port should be re-diffed against the merged commits (the report's own caveat for unmerged PRs).
2. The +21%/+34% figures are upstream's on upstream's hardware (2x RTX 5090, 8/60 GB RAM tiers); our
   fleet's gain is unmeasured, and a pack that fits the pool shows NEU by construction (nothing spills -
   the script's tier-diag WARN catches it).
3. The CPU-lane bit exception: with the CPU lane on (the production default), the residency shift can
   move the last bits of the answers. Whether our fleet's answers come out bit-identical is exactly what
   the T4 ab measures; if they differ, the manager grades the difference (this tree has no GLM KL tool -
   tools/qfn/kl.py is QFN's - so the diff positions + the tier lines are the evidence).
4. The interaction with our tree's extras upstream never saw: CONV_EXPERTS/CONV_UNION/CONV_SHADOW
   (the conversation allocation moves experts at boundaries - the ADMIT evictions queue is per-part and
   the boundary's (0) step runs before the refill, so the two compose, but no card run here proves it),
   the give-back/lend paths, and DFlash2's batched verify windows (the pt == 0 gate keeps provisional
   routes out of ADMIT by design). A --parallel run beside the solo ab would show the multi-conversation
   behaviour.
5. SAGUARO_GLM_DEMOTE/ADMIT are not in test_settings_doc's ENGINE_CHECKED list (they are development
   switches like their RAM_EVICT/RAM_FREE neighbours - the list is the R3 audit's frozen set, not a
   requirement); noted here so the next audit can decide.
6. The CHANGELOG line is owed at the merge with the 1.3.6 target (the house's: not at port time).

## Boundary disclosures

Everything ran inside the worktree, relative paths only; no path outside it read, listed or written (the
report source came from this repo's own git history - `git show f39bb5dcd:REPORT-up-maya-1207.md` - and
the PR's commits from the already-fetched refs/remotes/origin/pr/960; no network operation, no sub-agents).
The scratch evidence (the upstream file copies, the fidelity/region-TU generators, the stub headers, the
fake-engine test) stays untracked under scratch/port-maya-960/ except run.sh, committed with -f past the
gitignored scratch/ - the house way. This report is force-added past the shared info/exclude that names
REPORT-port-maya-960.md (the house way, per the sibling port reports); the PLAN stays uncommitted per its
own rule, and the plan's "never commit REPORT/PLAN files" yields to the run brief's explicit "write and
commit it" for this report only - the precedence the sibling reports recorded (9d2234182, d38c6bec3).
Named-path commits (each commit's --stat is exactly its named files), no Co-Authored-By / Claude-Session /
Assisted-by lines. No GPU run, no engine run, no nvidia-smi; the cards were not touched.