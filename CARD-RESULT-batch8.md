# p125u - mortar card batch 8 (test/p125-card8 = dev + g6 + p125u + g9, HIP gfx1201) - FAIL: SIGSEGV in kv_take on the grow

ik2_kv_start.sh, CONTEXTS="32768 262144" READ=20000 GROW=60000. At 262144 (KV start 32768, chunks of 4096):
- load: KVVRAM dev=0 chunk_mib=8 total=64 committed=8 free=56 experts_demoted=0 pools_vmm=1 units_returned=0
  (pools_vmm=1: the VMM pool is used now - batch 6's silent hipMalloc fallback is gone)
- 20K read answered "alpha"; the give-back worked: "gave back 2 K / V chunks of 8 MiB above position 23854: 6 of 64
  committed, 58 free (free 0.61 GiB)"
- the 60K growth read: the engine died at once - "FATAL signal 11", HTTP 503 after 0.5 s. Stack (addr2line on the
  test binary):
      libc memmove (+0x17bc52)  <-  libamdhip64.so.7 (9 frames)  <-  kv_take(Model&, unsigned long, std::string&)
      <-  kv_grow(Model&, int, std::string&, b...)  <-  main
  i.e. a HIP copy issued from kv_take segfaults in the host-side memmove: the copy's HOST side is the bad pointer
  (a RAM copy of an expert being demoted? a host staging buffer freed/unmapped, or sized from the old unit layout).
  Experts in VRAM 3072 before the crash, demoted 0 - the crash is in the first demotion's copy.
Log on mortar: /storage/llm/sag-cardtest/scratch/ik2-kv-start-card/engine-262144.log (lines 28-77).
Fix: find kv_take's hipMemcpy* calls on the demotion path; check each host pointer + size against what the round-4
unit layout gives (one allocation per unit), and that the expert's RAM copy exists before VRAM is unmapped. Also take
round 4's FIX-FIRST 1 (CUDA shrink index from `mapped` mid-unit) in the same round. Rerun on mortar: the same test;
pass = the growth read answers, experts demoted > 0, free VRAM rises.
