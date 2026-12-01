# CARD RESULT (manager, Paul's Tesla P40, 12-01 04:29 PST) - FIX-FIRST: the kkt kernel still fails to launch on sm_61

FIX-FIRST

Ran test/g14-p40 (dev f5a1fee43 + this branch) built with build-p40.sh on Paul's box, one 2K prompt with
SAGUARO_GDN_CHUNK=1 on GPU 1 (the P40): the engine log again says `gdn_chunk kkt: invalid argument` and the request
answers nothing (the same death as night 2).
The report's premise does not hold on Pascal: compute capability 6.x has NO dynamic shared-memory opt-in above 48 KB per
block (the 48 KB per-block limit is fixed on sm_60/61/62; the cudaFuncAttributeMaxDynamicSharedMemorySize opt-in up to
96 KB arrived with Volta, sm_70 - see the CUDA C++ Programming Guide's compute-capability table, "Maximum amount of
shared memory per thread block" = 48 KB for 6.x, and its note that only 7.x+ can opt in above 48 KB). So the unpadded
65536-byte tile cannot launch on a P40 or P100 either.
Fix: on cc < 7.0 the chunked GDN path must REFUSE (your gate's "0 = refuse" branch) with ONE start-up line and run the
default recurrence - unless the kkt tile can be re-blocked to fit 48 KB (e.g. a smaller S per block / two passes) without
changing the result beyond what SAGUARO_GDN_CHUNK already changes; say which you chose and why. Check the gate by
reading the device's cudaDevAttrMaxSharedMemoryPerBlockOptin (it reports 48 KB on sm_6x) rather than a hard-coded cc
table, so the rule follows the hardware. Keep the CPU arch-gate test, add the 6.x case = refuse. No GPU here; the
manager reruns the P40 check.
