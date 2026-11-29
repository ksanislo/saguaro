# P125u card test batch 3 (manager, mortar 9070 XT 16 GB / 96 GB RAM, HIP, test/p125-card3 = dev + latest P125u/w/x/y) - FIX-FIRST. Logs: ref/card-mortar-c3/ (summary.out = the test script's output, engine/server logs). Do not start servers or touch GPUs; build the engine in a NEW dir under scratch/ (CUDA sm_75 + HIP syntax check); commit each fix; FIX-REPORT.md.
PROGRESS: --max-context 262144 now LOADS with the same placement as 32768 (3072 experts in VRAM, K/V 1.31 GiB).
FIX-FIRST 1: the growth read past the committed start step (ik2_kv_start.sh GROW=60000) fails: HTTP 400 "the GPU ran
out of memory growing the context cache". Every expert is resident, so growing the K/V needs VRAM: the cache must take
it from the expert tier (demote the coldest experts to the RAM/host path, as the plan's steps 2-3 intended - "a
conversation that grows past the start step takes VRAM from the experts"), not fail. Find in the engine log where the
grow is refused and why the expert tier did not give way. Bar: the 60K growth read answers at 262144.
