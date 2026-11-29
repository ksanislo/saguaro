# P125u card test round 2 (manager, mortar 9070 XT 16 GB, HIP, test/p125-card2) - FIX-FIRST
Logs: ref/card-mortar-c2/ (engine-*.log, server-*.log, summary.out).
FIX-FIRST 1: --max-context 262144 STILL FAILS TO LOAD after this branch's fix round (32768 loads: every expert in VRAM,
K/V 1.31 GiB). Read engine-262144.log to the line it exits on: which allocation is still sized by the ceiling, and why
the fix round's change did not take on this path (HIP? the drafter path? a second buffer?). The bar is unchanged:
262144 loads with the same expert placement as 32768 on a 16 GB card, the drafter left out or in exactly as at 32768.
FIX-FIRST 2: if the load still takes minutes before failing, make the failed fit fail fast (as asked in round 1).
Do not start servers or touch GPUs. Build saguaro-ik2 for CUDA sm_75 in a NEW dir under scratch/ + a HIP syntax check.
