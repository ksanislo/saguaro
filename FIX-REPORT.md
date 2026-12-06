# FIX-REPORT.md - REVIEW-RESULT.md worked: every FIX-FIRST finding fixed, every nit fixed, one test module added

Responds to REVIEW-RESULT.md (review of d9c95b3bc..056f1b012 against PLAN-pw1-p40-sweep-split.md). All five
findings' fixes are committed, one per finding below; nothing was left unfixed. No GPU, no engine, no card was
touched: every check here is CPU-only in this worktree (the three test modules, `bash -n`, and fake-driver
simulations under scratch/). serve/qfn_engine.py is untouched (generated-file rule intact - the diff touches only
tools/card_tests/p40_sweep.sh and the new tools/test_p40_sweep_split.py).

## Finding -> what changed

### MEDIUM 1 - the card guard read the wrong card's compute capability for non-prefix gpu lists - FIXED (commit ccc4b2bb4)

tools/card_tests/p40_sweep.sh:938 - `cap = caps[pos] if pos < len(caps) else ""` became
`cap = caps[i] if i < len(caps) else ""`: caps is nvidia-smi's full per-physical-card list, so config card `i`'s
capability is `caps[i]` (as the name check two lines above already indexes it), never the position in the config's
gpu list. The `enumerate(idx)` loop header went with it. Verified by running the shipped guard's own python (heredoc
extracted) against a fake nvidia-smi on the review's two boxes: caps [6.1, 8.6, 6.1, 6.1] with gpu [0, 2] now
ACCEPTS (was: false refusal on card 1's 8.6), caps [6.1, 6.1, 8.6, 6.1] with gpu [0, 2] now REFUSES with
"card 2 is compute capability 8.6" (was: false acceptance of a non-sm_6x card). The prefix case [0, 1] is unchanged.
Both cases are now committed tests (see NIT 7).

### MEDIUM 2 - --lock-clocks could leave a card's MEMORY clock locked after the sweep - FIXED (commit 4f758a865)

tools/card_tests/p40_sweep.sh:1026 - the lgc success is now an append like the rmc one, and both carry the card:
`LOCK_DONE="${LOCK_DONE:+$LOCK_DONE }${ci}:lgc"` / `...${ci}:rmc"` (:1035). LOCK_DONE (:993-996) is now per-card
bookkeeping - "<card>:lgc" / "<card>:rmc" tokens - so one card's success can never overwrite what another card
took. Verified with a fake sudo/nvidia-smi on the review's exact sequence (card 0 lgc+lmc ok, card 1 lgc ok with
-lmc refused, the common Tesla case): LOCK_DONE ends "0:lgc 0:rmc 1:lgc" (the "rmc" survives) and unlock sends
-rgc to cards 0 and 1, -rmc to card 0 ALONE - previously -rmc went to neither card and card 0 kept its memory
lock. Now a committed test too (NIT 7).

### NIT 3 - unlock_clocks gave back on every card even where the sweep locked nothing - FIXED (commit 4f758a865)

Same change as MEDIUM 2, per the review's own note that per-card bookkeeping closes both: unlock_clocks
(:1046-1061) now iterates the LOCK_DONE tokens and issues -rgc/-rmc on the card each token names, so a card the
sweep locked nothing on (including a "?" max-clocks card the lock loop skipped) is never touched - no more resetting
a lock a different process may have taken on it during the sweep. The fake-driver test asserts no nvidia-smi call
at all reaches the skipped card 2.

### NIT 4 - dead variable in measure() - FIXED (commit 5a4dfd3a7)

tools/card_tests/p40_sweep.sh:1186 (old numbering) - `gnames = [n for n in gname.split(",")]` dropped; the jsonl
line's raw `gname` string and the argv unpack are untouched.

### NIT 5 - stale pointer in the MARK failure message - FIXED (commit 75a00fbb2)

tools/card_tests/p40_sweep.sh:1263-1268 - the "never took effect" exit text no longer advises "SAGUARO_Q8_SM60=0
joins the A/B" (a spec build_switch_list now refuses, its value equalling the documented off value). It now gives
the header's current advice (:131-136): bench SAGUARO_Q8_SM60=1 beside SAGUARO_SM61_Q8ROWS1=1 (its off arm =0), or
run with TABLE=1 and a filled sm_61 table - the packed Pascal kernel otherwise covers the same Q8_0 matrices.

### NIT 6 - a negative gpu index slipped past the bounds check - FIXED (commit ccc4b2bb4)

tools/card_tests/p40_sweep.sh:930 - `if i >= len(names)` became `if i < 0 or i >= len(names)`: python's
names[-1] reads the LAST card, so a config "gpu": -1 used to be guarded and reported as that card. Verified: the
guard now exits with "nvidia-smi has no card -1 (it lists 4)". Committed test included.

### NIT 7 - no committed test exercised the split path - FIXED (commit 730575b7a)

New tools/test_p40_sweep_split.py, 13 CPU-only tests in the house pattern of the two existing sweep modules (the
script's own functions and heredocs extracted and driven with fake configs / a fake driver / synthetic
runs.jsonl - no nvidia-smi, no card): the card guard on the review's two fake boxes plus the prefix and negative
cases (MEDIUM 1, NIT 6); write_cfg's explicit arms - off writes the documented off value over the config's own =1
(the sm_61-table PATTN fix), on writes =1, the noise arm touches nothing, api_key dropped, TABLE=0/1; the
per-card lock bookkeeping on the review's MEDIUM 2 + NIT 3 sequence with a fake Tesla driver (MEDIUM 2, NIT 3);
p40_gpu_state's flat/split is_split / state_sig fail-closed / run_sig DRIFT / fmt_state / max_clocks_by_card; the
table on a synthetic split runs.jsonl (a pair whose card 1 drifts is dropped and listed, the lock hint prints one
line per card with its own clocks); and --dry-run on a fake qwen4 split config (Qwen4 list, 16 switches, the SPLIT
banner) beside a one-card Flash-Next config - dry-run exits before the card guard, so no card is touched.
13/13 OK.

## Verification run after the fixes (all CPU-only, one module at a time)

1. `bash -n tools/card_tests/p40_sweep.sh` - clean (also covered by the disk module's bash-clean test).
2. `tools/test_p40_sweep_disk.py` - 13/13 OK (unchanged behaviour: the one-card and disk paths).
3. `tools/test_p40_sweep_report.py` - 5/5 OK (the flat one-card table reads exactly as before).
4. `tools/test_p40_sweep_split.py` - 13/13 OK (the new module above).
5. The review's two fix simulations re-run standalone before committing (scratch/fixcheck/): the guard's two fake
   boxes and the lock's partial-refusal sequence, each producing the expected accept/refuse and the expected
   -rgc/-rmc call list.

## GPU / card-machine tests left for the manager (deliberately not run here)

The report's list stands, with the review's addition to item 4:

1. The real 2x P40 split sweep on the issue #4 box: `CFG=<the split config> ./tools/card_tests/p40_sweep.sh`
   (Qwen4 list, 16 switches; the split is the unit under measurement, one table per config).
2. `qsa_pattn_parity` - SAGUARO_PATTN_SM60's identity target (the sweep runs it first when QFN_BUILD=<dir> names
   a build that has it).
3. The pre-Turing sm_60/61/70 build the Pascal-family switches need (SETTINGS.md:2347).
4. (Optional) the per-card `--lock-clocks` round-trip on the real split: confirm -lgc/-lmc land on BOTH cards and
   -rgc/-rmc give them back - and, after fix 2, ALSO the partial-refusal case (one card refusing -lmc, the common
   Tesla behaviour): confirm -rmc still goes out for the card that took it, and nothing at all for a card the
   sweep locked nothing on.

## Notes

- The open questions in REPORT-pw1-p40-sweep-split.md are untouched by these fixes (they are follow-up material
  the review also flagged as out of the plan's scope: docs/FEATURES.md:398 and docs/DIVERGENCE.md:575-580 still
  call the sm_61 table empty, DIVERGENCE's dangling ref/ citation, MODEL_KIND's family/model_name key to
  re-check against the tester's real config, the off-value table read off getenv sites, the Qwen4 list being a
  superset).
- FIX-REPORT.md is named by the shared info/exclude like REPORT-*.md, so it is force-added past it - the house
  way for a deliverable of this kind.