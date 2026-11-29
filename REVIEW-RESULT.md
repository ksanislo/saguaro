# G6 card test (manager, mortar RX 9070 XT, HIP, GLM-5.3 Maya-L; test/p125-card5 = dev + P125w + G6 + PR-take-1) - FIX-FIRST
Logs: ref/card-mortar-c5/summary.out (the 1M phase's engine log was overwritten by the 262K run that followed; engine_32768/262144.log are the 262K run). Work from the code; add a per-chunk log line that names any growth or ceiling-sized work so the next card run shows it.
PASS at 262144 (with P125w): pinned 0 MiB at load at 32768 and 262144, the 20K read 0.79x. So the HIP granule arena works.
FIX-FIRST 1: at --max-context 1048576 (this branch's new default/menu) the pinned start is 0 MiB too, BUT the same
20000-token read takes 1275.9 s vs 105.1 s at 32768 = 12.0x (floor 1.30); the log says "pinned latent cache grows with
use: 0 MiB at start, up to 11.81 GB". Compare engine_1048576.log with engine_32768.log per prompt chunk (wall, the copy
lane, pcie ram/disk GB, ring wait) and find what a 1M ceiling changes DURING a 20K read: a growth step or a buffer
sized by the ceiling instead of what the read writes (11.81 GB pinned would take mortar's page cache - Maya-L streams
its experts from disk, so that alone could explain the 12x), a per-chunk scan over the 1M capacity (DSA indexer /
selection sized by max context?), or a reservation. Fix it so the read at 1M costs what it costs at 32768 (<= 1.30x),
memory following what the conversation writes. Do not start servers or touch GPUs. Build saguaro-glm for CUDA sm_75
in a NEW dir under scratch/ + a HIP syntax check; commit each fix; FIX-REPORT.md.
