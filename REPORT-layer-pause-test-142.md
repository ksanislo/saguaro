# REPORT-layer-pause-test-142 - the layer-pause check must not fail on a rounding-level difference

## What changed (no engine change)
- `tools/card_tests/layer_pause_verdict.py` (new): the verdict, pure. A differing text alone is no FAIL:
  FAIL only if the pair differs in every round (at most 2 more rounds are run) or an answer is broken
  (empty, a fragment repeated back to back, M = 0); PASS with a NOTE naming the first differing character
  otherwise. When the server returns top logprobs, the first differing token's gap judges instead (gap
  < 0.1 nats, decided here, = near tie = NOTE; a large gap = FAIL at once) and the verdict says so.
- `tools/card_tests/layer_pause.sh`: phase L is now a round function (cut positions re-drawn per round);
  the verdict section runs up to 3 rounds of (cut read + fresh control) and takes layer_pause_verdict's
  verdict; the asks carry `logprobs: true, top_logprobs: 5`. The old one-shot residency-floor probe
  (control re-run once) is replaced by the rounds. The engine restarts between rounds: the cut read and
  the control each need a session dir the other's saved conversation cannot poison ("same server" read as
  one script run - a no-restart retry would be answered from the conversation cache and test nothing).
- `tools/test_card_tools.py`: the LayerPauseVerdict class now drives the new module's CLI (its old heredoc
  comparators are gone).

## Tests run (CPU only) and results
- `tools/card_tests/test_layer_pause_verdict.py` (the plan's step-2 module): 10 tests, OK - the same; one
  near tie in 3 rounds; differs in all; broken text (empty, loop, loop-then-text); nothing reused (M = 0);
  logprob near tie / large gap / floor; the CLI's exit codes.
- `tools/test_card_tools.py` (the module this change touches): 34 tests, OK (bash -n, the bash-3.2 lint,
  the rewritten verdict class, the config writer, the slot-read block).
- `bash -n` + `tools/check_bash32.py`: clean. Smoke of the script's real verdict loop under stubs
  (scratch/smoke142-loop): differ-then-reproduce PASSes with the NOTE; three differing rounds FAIL, rc 1.
- HIP: no HIP part - the branch changed no C++/HIP file, so no HIP syntax check is owed. CUDA: none touched.

## Card run left to the manager (GPU, not run here)
`CFG=<model>.json tools/card_tests/layer_pause.sh` on the RX 9070 XT: it must show the rc1-round7 shape
(the 1-in-9 wording split, ref/rc1-round7-FAIL.txt) now ending in PASS with a NOTE, the rc2-round7-pass
shape unchanged, and a real divergence still FAILing.

## The engine reading: what can differ between the two reads (file:line; no engine change)
1. Chunk borders after the cut: the resumed run's chunk grid starts inside the old run's - the continuation's
   own c0 is 0 at the paused chunk, run-relative figures do not carry across runs
   (engines/qfn/include/saguaro_qfn/program/layer_pause.hpp:23-25); a pause applies only when the saved chunk
   is whole in the new run's grid (layer_pause.hpp:56-61; the decision at prefill.cpp:3832-3843, with the
   resumed chunk's embeddings skipped, prefill.cpp:3845-3846); the resumed chunk runs from the saved layer
   with re-seeded layer ordinals (prefill.cpp:4288-4295; layer_pause.hpp:71-74).
2. The grid's phase therefore differs after the cut: the same tokens land in different GEMM groups, the
   reduction order differs, the FP32 rounding differs - a rounding-level difference that only matters where
   the top-2 logits sit at a near tie.
3. Which experts lie in VRAM: the two reads run on separate engine starts; the cut run's expert cache was
   warmed by the short OK request and its own read, the control's is fresh. Per-entry routing picks resident
   (VRAM slot), streamed (PCIe ring), peer or CPU (engines/qfn/src/prefill/prefill.cpp:6120-6133); each run
   reports "routed entries: VRAM x%, PCIe, CPU; adaptive tier: N swapped in"
   (engines/qfn/src/program/generate.cpp:19199-19209; the rc1 log: VRAM 62.4%, CPU 37.6%).
4. Different residency at the fork means a token's expert output is computed on different data placement -
   a different kernel's rounding, again only visible at a near tie.
5. CPU or card path: non-resident experts can go to the CPU pool instead of the card
   (prefill.cpp:238-240, SAGUARO_PREFILL_CPU_SHARE; prefill.cpp:5006-5012 the CPU rows, combined into Dm
   at prefill.cpp:6138-6155); the CPU/card split is measured from timing each layer (cpu_share_now,
   prefill.cpp:5170-5180), so the two runs split differently by nature, and the CPU experts stay on the
   VNNI kernel - not the card's (generate.cpp:3323-3324).
6. All three are rounding-level and none is the pause's fault - which is why a differing text alone is no
   FAIL any more; the reads' figures (M > 0, the sums) are still checked by the script itself, before the
   verdict.

## Open questions
- TIE_GAP = 0.1 nats is my decision (the plan gave no number): if a card run shows a near tie parting with
  a larger gap, the manager may raise it in layer_pause_verdict.py.
- QFN's engine reports no top logprobs (serve/server.py:4992-5004 pops the ask; serve/test_logprobs.py:270),
  so on the cards the rounds carry the verdict; the logprob path only fires on an engine that reports them.