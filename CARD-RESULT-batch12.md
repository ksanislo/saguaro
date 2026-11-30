# p125u - mortar card batch 12 (test/p125-card12 = dev c581e882b.. + p125u + g9, HIP gfx1201) - FAIL: GPU illegal access in kv_take

ik2_kv_start.sh, CONTEXTS="32768 262144" READ=20000 GROW=60000. At 262144:
- load: KVVRAM dev=0 chunk_mib=8 total=64 committed=8 free=56 experts_demoted=0 pools_vmm=1 units_returned=0
- 20K read answered; give-back: 2 chunks (free 0.61 GiB), then 7 chunks (free 1.46 GiB) - works
- the 60K growth read: engine exit 1, HTTP 503 in 0.2 s:
      saguaro ik2: cudaStreamSynchronize(g_s): an illegal memory access was encountered (src/ik2/ik2_main.cu:2246)
  i.e. the sync before the pool's give-back unmap (the step-3 copies' wait) reports a GPU fault from work queued earlier
  in kv_take (batch 8's host-side memmove SIGSEGV is gone: this is now a DEVICE-side fault). experts_demoted stayed 0.
Log on mortar: /storage/llm/sag-cardtest/scratch/ik2-kv-start-card/engine-262144.log (lines 50-61). The kernel log on the
box (sudo journalctl -k) has the amdgpu page-fault line with the faulting address; the manager can read it for you.
Find which queued operation in kv_take (step 1 victims -> host, step 3 survivor moves, the VA-range copies) touches an
address outside a mapped unit: on ROCm a kernel or copy over a range's VA past `mapped` (or into a unit about to be
unmapped) faults. Print each queued op's [dst, dst+bytes) and the range's mapped extent under SAGUARO_DEBUG_VA.
Rerun: the same test; pass = the growth read answers, experts demoted > 0, free VRAM rises.
Nov 29 18:33:36 mortar kernel: amdgpu 0000:03:00.0:   in page starting at address 0x00007fa3336cb000 from client 10
Nov 29 18:33:36 mortar kernel: amdgpu 0000:03:00.0:          Faulty UTCL2 client ID: TCP (0x8)
Nov 29 18:33:36 mortar kernel: amdgpu 0000:03:00.0:          MAPPING_ERROR: 0x0
Nov 29 18:33:36 mortar kernel: amdgpu 0000:03:00.0:          RW: 0x1
