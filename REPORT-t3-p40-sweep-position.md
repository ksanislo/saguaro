# T3 (1.2.5/1.2.6) - the P40 sweep's night-2 numbers are an in-sequence position effect, not the switches

Plan: `PLAN-t3-p40-sweep-position.md`, worked at branch `saguaro/q1-t3-p40-sweep-position` off dev `433e34680`.
Commits: `df9ec2f02` (step 2, the tool), `9b89f24a2` (step 3, the tests), this report. Step 1 produced analysis
only (scratch/, gitignored - the script is `scratch/t3_analyze.py`, its output `scratch/t3-analysis.txt`), so it
had nothing tracked to commit. No GPU was touched: everything ran through `--report-only` / `--dry-run`, which
exit before the card guard, the config and llama-swap; no engine, no GPU binary, no nvidia-smi call.

## Step 1 - what the data says (ref/run2-runs.jsonl, 72 runs, replayable with scratch/t3_analyze.py)

1. **The card state was one state the whole night.** All 72 runs carry ONE `run_sig`
   (`sm=1531 mem=3615 max 1531/3615 limit=250.00 throttle mask=0x0`), and every run's *during* sample drew only
   ~60 W - in the fast runs too. t2's same-clock-state filter therefore said "same" for every pair and trusted
   all of them; it was right about the card and blind to the box. A P40 drawing 60 W at max clocks is a card
   waiting for data, in BOTH states - the tokens-per-second being measured is the host's feed, not the card's math.
2. **The runs alternate host-side states almost perfectly.** `dec_0` is bimodal with a huge gap (38 runs
   11.6-13.3, 34 runs 21.4-22.8, split 13.3 -> 21.4), and **61 of the 71 consecutive-run transitions flip**
   state. The ten non-flips are runs 0->1, 1->2, 2->3 (sweep start-up), 7->8, 44->45, 47->48, 53->54, 55->56,
   69->70, 70->71 - phase slips, not a different pattern.
3. **The state belongs to the SERVER and flips at every new one; inside a server it persists.** A slow run's
   SECOND measured request is still slow (`dec_8192` 13.4-16.9 on slow runs vs 20.2-22.6 on fast runs), so
   in-run warm-up cannot equalise anything; and `read_8192` moves the OPPOSITE way (slow-state runs read the
   8K prompt at 304-350 tok/s - one outlier 187.2 at run 5 - fast-state runs at 237-252), which rules out
   "more work in the slow state": the two effects pay for each other, and the second-arm runs' total durations
   are equal in both states (S 109-134 s, F 113-119 s). The ~55 s difference between the file-order gaps is the
   per-pair throwaway warm server that runs only before the FIRST arm (first-arm gap 171 +- 4 s, second-arm
   116 +- 4 s).
4. **Therefore the pair rotation decided every result.** The first arm of a pair ran slow in 31 of 36 pairs,
   the second fast in 29 of 36; each pair is exactly two runs, so each switch's `(p + i) % 2` rotation parked
   one arm permanently in the fast half of the alternation. Recomputing the table's own same-card-state pair
   deltas reproduces every row: on-arm-in-fast-slot gives ~+37% (ATTN_V3 +37.6, Q8ROWS1 +41.7, ...),
   on-arm-in-slow-slot gives -2 to -13% (NOWAIT -13.5), and the **NOISE arm - identical binaries against
   themselves - produced the same artefact: pair deltas +76.8% / -43.5% / -1.4%, mean +10.7%, and its +76.8%
   was printed as the sweep's noise floor.** The deltas measured which arm won the coin, not the switch.
5. **Why --warm did not help, and why the alternation is a 2-cycle.** A warm pass of load+16 tokens touches
   the page cache nothing like a full measured pass; on a 32 GB box running a model whose experts stream, the
   measured evidence is that a FULL pass leaves the cache in the state that makes the NEXT server start in the
   opposite state (S->F and F->S both hold through the sweep), while the short warm pass leaves the cycle
   untouched. A run's state therefore comes from what the server immediately before it did - the only
   predecessor shape that puts BOTH arms of a pair in one state is an identical full predecessor before each
   measured run.
6. **The second greedy hash is a second, separate finding.** One binary, greedy (temperature 0) probes, two
   hashes: 58a48a2a on 64 runs, 586cba78 on 8. The eight are not the slow state - seven of the eight are FAST
   runs (7/34 fast, 1/38 slow): the output split is not the 12/22 split. Greedy output cannot diverge without
   the bits differing upstream, so the engine ran a different placement/kernel path for those runs as a function
   of the run's host-memory situation - e.g. experts resident vs streamed giving different kernels. runs.jsonl
   records no engine-log path (keys: switch/pair/arm/fig/gate/ident/gpu/gpu_state/ts), so this cannot be pinned
   down from the data we have: it is the open question for the engine, and the identity gate keeps saying
   DIFFERS for those rows (NOISE 2/3 differ), which is the tool honestly refusing to vouch for bit-exactness on
   this box in this state.

## Step 2 - what changed in tools/card_tests/p40_sweep.sh (commit df9ec2f02)

* **The table pairs on the MEASURED state, not only the card state.** `dec_0`'s largest sorted gap (>20% of the
  split point, >=2 runs each side) splits the sweep into a fast and a slow cluster; a pair whose arms fall on
  opposite sides is now dropped like a drift pair - new kind `speed`, shown in the state column and in the
  dropped-pairs list with both speed letters. Chosen over the plan's other candidates *because of the data*:
  an in-server warm-up already existed (16 tokens) and did not equalise night 2; a second measured pass inside
  the same load measures the same state (finding 3); ABAB-with-first-discarded keeps a pair that still straddles
  the 2-cycle. Only an identical predecessor per arm does not.
* **A `sequence-position check` section in the report**: prints the split, the alternation rate
  (`SEQUENCE ALTERNATION: 61 of 71 ...` above the 60% threshold), and every switch whose on/off arms saw a
  different fast/slow split (`RUN-ORDER BIAS`), so a still-present correlation is loud instead of averaged.
  The per-run state lines gained the speed letter; the hints block distinguishes host-side (--warm) from
  card-side (--lock-clocks) bimodality. The NOISE arm is kept; its floor is now computed only from same-speed-state
  pairs (on the night-2 data: +76.8% -> +6.9%).
* **`--warm` re-cut to what the data supports**: from a 16-token throwaway before each PAIR with the env
  deliberately unset, to the ARM's OWN full throwaway pass - same config, same env (the switch included: both
  arms then get an identical-in-every-way-but-the-switch predecessor, symmetric and unbiassable), same request
  sequence - immediately before EVERY measured run. `warm_decode` is gone; `measure` gained a `record=0` mode;
  the plan/estimate counts one full pass per measured run; resume skips a warm for an arm already recorded.
  `warm_run NOISE 0 0` (the sweep's own cold start) is gone - every run now has a real predecessor.
* Header/usage text rewritten around the night-2 diagnosis so the next window reads its own table correctly.

Re-reporting night 2 with the fixed tool (`scratch/t3-newtable-run2.txt`): the +37% rows read `-` with
`0/3 same! 3 speed`; NOISE reads `-1.4%` on its one same-state pair with noise floor +6.9%; the position
section names the 61/71 alternation and the ten biased switches; the DIFFERS list now carries every pair whose
two hashes genuinely disagree. Without `--warm` a future alternating sweep will produce mostly refused pairs and
the flag - fail-closed, as the tool's identity gate already does.

## Step 3 - tests (commit 9b89f24a2; CPU only, no card, no model, no engine)

New `tools/test_p40_sweep_report.py` (also auto-discovered by the CI `tools` job) writes synthetic runs.jsonl
under `scratch/` and drives the REAL `p40_sweep.sh --report-only` path:

* alternating figures (night 2's shape) -> **no delta anywhere**: every row `0/2 same! 2 speed`, no `%` in any
  row, no noise floor, SEQUENCE ALTERNATION + RUN-ORDER BIAS named;
* arms that pair within each cluster keep a real `+20.0%` and are NOT flagged;
* a single-cluster sweep gets no speed machinery and no section at all;
* night-1 style lines with no `gpu_state` still pair as unrec and still report their delta;
* a missing runs.jsonl is said, not faked.

Ran, one module at a time: `tools/test_p40_sweep_report.py` **5 OK** (with the venv python and with plain
python3), `tools/test_card_tools.py` **7 OK** (its `bash -n` gate covers the rewritten sweep script).
Additionally: `bash -n` clean; all seven `<<'PY'` heredoc blocks in the script compile
(`scratch/t3_compile_heredocs.py`: 7 blocks, 0 bad); `--report-only` over `ref/run2-runs.jsonl` (copied to
scratch) and `--dry-run --warm` printed as described above.

## GPU work left for the manager (nothing here was run on a card)

1. The rerun itself, next 23:00-07:00 window on Paul's P40: `CFG=<qfn config> PAIRS=3 FRESH=1 ./tools/card_tests/p40_sweep.sh --warm`
   (FRESH=1: the old alternating lines would only add speed-dropped pairs). Expect every measured run to be
   preceded by `-- warm-up for <switch> pair P arm=A ...` in the log; the table's sequence-position check should
   report few flips and same-state pairs; if --warm does not break the cycle on the box after all, the table
   says so and keeps the deltas refused.
2. `./tools/card_tests/p40_sweep.sh --check-only` once before the window to pin the live llama-swap `/running`
   shape (it was never run here - it talks to production).
3. `--lock-clocks` remains the operator's call; night 2 proved the clocks were NOT the problem, so it is not
   needed for the position effect.

## Open questions

* The exact host-side mechanism (page-cache LRU ordering vs an engine-side residency/pin decision at load): the
  jsonl has no engine-log path and no memory counters. Suggestion for the rerun: have the sweep capture
  `free -m` / MemAvailable next to the gpu_state samples and keep the engine logs - that would settle it and
  name the placement path behind the second greedy hash.
* The two greedy hashes from one binary (58a48a2a x64 / 586cba78 x8, seven of the eight in the FAST state): an
  engine question - which expert placement or kernel path can differ between two identical greedy runs, and can
  it be made to log itself? Until it does, bit-exactness cannot be vouched on this box at all, switch or no switch.
* Why a full pass flips the state deterministically (a strict 2-cycle: S->F and F->S both hold) rather than
  settling hot: consistent with a file around the size of RAM whose anon + cache footprint evicts the other
  half's first-touch pages, but only engine-log load/read timings from the rerun can confirm it.
* The ten phase slips (seven S-S, three F-F): candidate is a neighbour job on the shared box nudging the cache;
  the report's alternation rate makes any recurrence visible.
