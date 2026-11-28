# P125u card test (manager, mortar RX 9070 XT 16 GB, HIP, 11-28) - FIX-FIRST

Build: test/p125-card (dev + P125b/e/o/u + the other 1.2.5 branches), saguaro-ik2 for gfx1201, run with
tools/card_tests/ik2_kv_start.sh (CONTEXTS "32768 262144", READ 20000, GROW 60000). Logs: ref/card-20261128/.

- 32768: loads. Every expert in VRAM (11.4 GiB), K/V 1.31 GiB, 20K read HTTP 200 in 23.6 s. Drafter left out,
  0.21 GiB short (fine on a 16 GB card).
- 262144: FAILS TO LOAD after ~5 min. The engine says the global layers' K/V is laid out for the first 32768
  positions as growable chunks ("the experts keep the freed 7.0 GiB"), then:
    `saguaro ik2: --cache-gb too small: need at least 547 MiB`
    `NOTE maya-ik2: the drafter left out: beside it the cache would not hold every expert (11.73 GiB short)`
  and exits.

FIX-FIRST 1 (HIGH): something besides the global layers' K/V is still sized by --max-context (the ceiling), not by
the committed start step. Candidates to check first: the drafter's context rows (ik2::draft::load gets c.C and
g_kv_commit - is its K/V committed elastically or for the ceiling?), anything the drafter attempt allocates that its
destroy() or the cudaFree(g_taps) path does not give back, the prompt-lookup window / room, the sliding/local layers,
the RoPE/position tables, logits/scratch sized per position. Measure each at 32768 vs 262144 (print the VRAM each
allocation takes at load) and make every per-position buffer follow the committed step (grow with the conversation, as
the global K/V does) - the bar: --max-context 262144 loads with the same expert placement as 32768 on this card.
FIX-FIRST 2 (MEDIUM): the failing load took ~5 min before the engine exited (12:51:08 -> 12:56:23). Find what ran
that long (the drafter attempt at the ceiling? a loop over kv8?) and make a failed fit fail fast.
NIT: the drafter attempt loop logs nothing while it tries; one line per attempt (kv8 0/1, bytes short).

Do not start servers or touch GPUs. Build saguaro-ik2 for CUDA sm_75 in a NEW dir under scratch/ (and a HIP syntax
check if the change touches HIP-specific code). Commit each fix; write FIX-REPORT.md.
