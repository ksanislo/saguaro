# X2b review - the prefetch solo gate, the lane-plan guess, the per-token counters: MERGE-WITH-NITS

MERGE-WITH-NITS. `git diff 66e9d765b..HEAD` = 4 commits (`9fb00d6a3` gate, `746ed594f` lane plan, `a8bd16846`
counters, `9ab0d6ec6` report+CHANGELOG), 8 files, +357/-21. Nothing here changes who computes an expert: every new
line moves bytes or prints numbers, and with the switch off no line moves. Two medium findings are coverage gaps of
the new opt-in heuristics versus what the plan/report claim they cover - they do not break exactness, the default-off
path, or any card row's answers, so they read as nits-to-follow-up, not merge blockers.

Verified myself (CPU only, one module at a time, no GPU touched, no engine run):
* `g++ -std=c++20 -Wall -Wextra` of `qfn_prefetch_test.cpp + qfn_prefetch.cpp`: clean; ran: `all checks passed`
  (scratch/qfn_prefetch_test).
* CPU-only `cmake` configure of engines/qfn (no toolkit on this box) + `--target qfn_prefetch_test` +
  `ctest -R '^qfn_prefetch_test$'`: 1/1 OK (scratch/build-qfn, scratch/*.log).
* The report's CUDA-13.1 claims (strata_engine + saguaro-qfn built, -fsyntax-only host views) are not re-verifiable
  here: no nvcc on this machine. GPU builds and every other test module stay with the manager - list at the end.

## Findings

MEDIUM

1. **The lane plan's auto-wire misses the peer/helper tiers - on those layouts X2's rule is not "untouched"**
   (generate.cpp:12339 `lane_plan = ... : (multi_gpu ? 0 : 1)`; expert_source.cpp:5420 hook condition
   `d.pf->lane_plan != 0 && d.peer == nullptr && d.remote_count == 0`; qfn_prefetch.cpp:63 `if (lane_plan) return;`).
   `multi_gpu` means a layer split (generate.cpp:3611); `d.peer` comes from `--peer-device` and `d.remote_count`
   from `--expert-cache-remote` (generate.cpp:7913-7943), neither of which needs a split. So a peer- or
   helper-card engine on a "single card" defaults to `lane_plan=1`: the hook stands the record filter down
   (stamps ALL picks, X2's stamping) but `list_locked` still drops the heat step - the candidate list becomes
   recents-of-all-picks-without-heat, which is neither rule. REPORT lines 37-38 state "Multi-card layouts keep
   X2's rule (recents of all picks + heat) untouched" and that the hook "stands the rule down ... when a peer or
   helper card is present" - the stand-down covers the record side only, not the list. Guesses only move bytes, so
   nothing is wrong; the layout just silently loses its heat fallback. Fix: wire the default from the tiers it
   actually knows at that point (`multi_gpu || peer.valid() || drive.d.remote_count > 0 ? 0 : 1`), or make the
   hook's stand-down also relax the list. Forced `SAGUARO_QFN_PF_LANE=1` on a split mixes the same two rules.

2. **The gate never engages in the non-pipelined batch loop, the single-card 2/4-chat rows.** The `decoding` count
   is maintained only in the pipelined pump (generate.cpp:16464, 16522, 16737 sub; 16743 add), and the pump runs
   only when `piped = o.batch > 0 && o.batch_groups > 1 && n_pipe > 1` (generate.cpp:15827; selection at 20446
   `piped ? pump(true) : batch_step()`). `n_pipe > 1` needs a layer split, so any single card - the RX 9070 XT the
   plan's card rows were read on - decodes multi-chat batches in `batch_step` (generate.cpp:15541, up to
   kVerifyMaxT conversations per window) and never touches `decoding`: the gate stays open and X2's guesses fly
   through 2- and 4-chat rows exactly as before. The plan's headline ("prefetch only while ONE conversation
   decodes") therefore lands only on split-card pipelined layouts (the 4x T4 row), and REPORT item 3's card-row
   expectation "on the 2-chat row the gate - guesses stop and `layer steps gated` grows" is unreadable on the
   single-card rows. Open question 1 lists the solo-beside-batch and two-process edges but not this one. Either
   maintain the count around batch_step's window too (it knows `A`/`S` per window at 15541) or state the
   limitation in the report before the card run reads the rows.

LOW

3. **PfSnap reads the ring's counters outside its mutex.** generate.cpp:23744-23748 and 24876-24879 read
   `fs->hits / cpu_hits / wasted` (plain `uint64_t`, foresight_swap.hpp:76-79) with no `smu_`, while `take()`
   (expert_source.cpp:6953-6958) and `request_locked()` (7041) mutate them under `smu_` - the RouterLookahead
   feeds `predict` from another thread (foresight_swap.hpp "any thread"), so the read is a data race (formally UB;
   benign torn/stale values on the target platforms). The pf fields beside it use the locked accessors, so a
   printed row can mix instants (hits-delta below cpu_hits-delta). The neighbouring DecSnap reads the dispatch
   counters unlocked the same way (generate.cpp:23734-23742) - the pattern is inherited and the line is
   diagnostic-only, but a locked snapshot pair would be exact for free.

4. **`gated` counts hook steps, not decode steps.** REPORT line 29 claims "the hook only fires during decode
   windows anyway": the hook (expert_source.cpp:5418-5436) runs on every multi dispatch, prompt-read windows
   included, so while a duo group window decodes, a beside-read's layer steps also count as gated and inflate the
   "layer steps gated" figure. Numbers only.

5. **Gate join is one step behind the launch it guards.** generate.cpp:16743 adds `G.active` after
   `batch_launch` returned and before the serve-thread `wake()` (16745); if a window's early layers dispatch
   inside/beside its own launch before the add is visible, that window's first layer steps slip through the gate
   while a second group already decodes. Sub-millisecond, at most a window's worth of guesses, heuristic effect.

NITS

6. **The report miscounts its own tests.** REPORT:83-87 says "now 33 checks ... plus the five gate checks ... and
   the four lane checks": qfn_prefetch_test.cpp has 32 `check()` calls - 24 X2 (unchanged, verified against base)
   + 5 gate (test lines 202-227) + 3 lane (232-252); the report's own parenthesis lists exactly those three.

7. **The pump's four gate sites, the `wasted` accounting and the per-request row have no CPU coverage.** The five
   gate + three lane checks exercise `QfnPrefetch` for real (gate open/closed/gated-count/recents-survive,
   heat-dropped/heat-intact), but the ring side (`served`/`wasted`/`cpu_hits`) and the add/sub balance live in
   CUDA-side code the CPU test cannot pin - acknowledged in the report; this review verified them by reading only
   (see the balance walk below). The card rows are their first real run.

## Checked clean (with the file:line evidence)

* **Exactness.** `take()` keeps its behaviour; the `cpu_lane` flag (default false, expert_source.cpp:5344 is its
  only caller, passing `seen_miss < nmiss - m`) only gates `++cpu_hits` (6958). `seen_miss` counts exactly the
  `nmiss` population (residents/peer/helper/tail-skips/out-of-range all skipped in both - compare 5277-5281,
  5300-5312, 5325-5349). `served` is set only on the success path of `take` (6953) and cleared on every reuse
  (7047); `wasted` skips kDropped slots (7038-7041), `dropped` keeps those - the documented floor. `ring_pick_slot`,
  the plan's kd assignments, the PCIe pick and the publish/fetch order are untouched, so with the switch on or off
  each layer's plan still decides every expert byte-for-byte.
* **Switch off = nothing moves.** `pf` exists only inside the `SAGUARO_QFN_PREFETCH` block (generate.cpp:12316-12346);
  every new site is `d.pf != nullptr` / `drive.d.pf != nullptr` guarded (5418, 16464, 16522, 16737, 16743, 23744,
  24872-24874); the new INFO field and the per-request row print only with the ring present. With
  `SAGUARO_FS_SLOTS` alone (ring, no prefetch) only the report line grows two fields whose values are the truth
  (report() locks `smu_`, expert_source.cpp:7065) - the same wording-growth the X2 review already accepted.
  Metal stays excluded at 12316 (`#ifndef SAGUARO_GPU_METAL`); `qfn_prefetch.cpp` is std-only plus `<atomic>`.
* **Gate add/sub balance.** `G.active` is written only at group start (generate.cpp:16645/16648/16683, k==0 pick),
  never mid-window; one add at the first successful launch (16743), subs at every close: MTP verdict close (16464),
  plain last stage (16522), vram-short abort `k > 0` (16737, stage 0 failing added nothing). `end_slots_vram` has
  no other exit; `G.inflight = false` appears nowhere else. Every path that could leak (pump `return false`,
  `pm_verdict`/`pm_collect`/launch hard failures) is fatal - the ERR line ends the engine (18472 `AdmEnd::fatal`,
  20446/20528 `return 1`), so a leaked count cannot outlive the process. A solo/batch-one window adds 1 or 0 and
  the gate (>1) stays open, matching the report.
* **Locks.** No nested acquire of the same lock anywhere in the diff: the gated branch of `ask()`
  (qfn_prefetch.hpp:124-128) takes `mu_` and returns before the main branch takes it; `request_locked` is called
  only under `smu_` (note_miss 6983-6984, predict 6989-6990) and takes nothing itself. The one cross-lock path is
  the X2-inherited order `pf.mu_ -> fs.smu_` (ask -> issue -> predict); no path takes `smu_` then `mu_`.
  `decoding` is a relaxed atomic read/written by pump and dispatch threads - a gate, never a correctness input.
* **Threads/stdout.** All new output is stderr (`saguaro serve:` lines, prefetch rows) or the startup INFO printf;
  the protocol's stdout lines (BT/BDONE/ERR) are untouched and un-interleaved. The pump sites print nothing new.
* **Generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the diff and none is owed:
  the new `pf_lane=` rides the generic `INFO k=v` parser (server.py:1277-1279); no extract run needed, none run.
* **Paths/secrets.** No absolute paths outside the repo and no secrets in the diff (`ref/t4-qfn-ab.log` is an
  in-repo file the report cites); CHANGELOG change is the 1.2.9-draft line rewrite. Commits: one per plan step,
  message/file sets match the report's table.
* **Tests exercise the change.** The five gate checks pin `ask`-hands-nothing-above-1, gated-vs-layer-step counting,
  open at 1 and 0, recents surviving a gated spell, four chats; the three lane checks pin heat-alone-guesses-
  nothing, recents-only-without-heat, and X2's rule intact at flag 0. Base's 24 checks unchanged. Rebuilt and run
  above: pass.

## Left to the manager (no GPU here; per the report's list, plus one addition)

1. CUDA engine build+link (sm_75; sm_61 on a CUDA-12 box) and the HIP build; `strata_engine`/`saguaro-qfn` targets.
2. Full `ctest` on a build machine.
3. Card rows on the live config, T4 + 9070 XT: solo / 2 chats / long read, on vs off, answers token-identical,
   tok/s delta; read `pf_lane=`, the 2-chat gate rows (`layer steps gated` grows - batch-pipelined layouts only,
   finding 2), the per-request per-token row, `never-served copies` on the ring line.
4. One `SAGUARO_QFN_PF_LANE=0` row per single card, one `SAGUARO_LOOKAHEAD=0` row, one `SAGUARO_FS_VERIFY=1`
   byte-check row.
5. Default-off check: a plain run logs nothing new.
6. Add: one 2-chat row on a layout where `batch_step` serves it (single card, `--batch-groups` unset or 1) -
   finding 2 predicts the gate will NOT fire there and guesses keep flying; and note for the peer/helper rows
   (finding 1) that `pf_lane=1` there runs the mixed rule.
